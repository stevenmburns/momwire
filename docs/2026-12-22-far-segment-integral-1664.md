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
- **razor2p, bs1, pulse**: unchanged, bit for bit; `far_elements` returns
  `element_currents`' `(mid, moment)` for them. razor2p's and bs1's current
  is linear inside a segment, so the trapezoid already is its integral.
  pulse's expansion is piecewise constant: the trapezoid is kept for it as
  its established readout, not because it is pulse's exact integral. bs1 is
  held at the seam (`test_bs1_keeps_the_trapezoid_at_the_seam`): its served
  printout is the trapezoid's, and not the Gauss sources'. The C++ seams
  build degree 2 only (a literal in their `build_basis` call), so bs1 never
  reaches a C++ far field; the C++ `degree >= 2` gate is defensive.
  (Since momwire#1782 the B-spline executables also answer as bs1 and bs3,
  and that gate decides their far fields.)
- **feed_break's fed segment** (bs2, momwire#2407) is integrated as its two
  halves, the rule on each, because the basis breaks at its centre (a knot of
  multiplicity 2, so the current has a slope kink there). See oracle 1b.
- **RP 2 / RP 3 cliffs** pick the medium per SEGMENT, as NEC does: every
  Gauss source of one segment reflects off the medium its segment's midpoint
  lands on. See "Cliffs" below.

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

### 1b. feed_break's halves (`test_feed_breaks_fed_segment_is_integrated_half_by_half`)

The same closed form, over each span of the SOLVED mesh: the oracle reads
the solver's own `arc_at_knot`, so it does not share `far_elements`'
halving arithmetic. bs2, feed_break on, the 10 m dipole at N = 11. The fed
segment is solved as two spans, so there are 12 spans.

| route | vs the closed form (upright / tilted) |
|---|---|
| the rule on each half (served) | 4.5e-16 / 5.2e-16 |
| one 4-point rule across the kink | 4.6e-4 / 4.3e-4 |
| the trapezoid | 1.0e-2 / 9.9e-3 |

### 1c. A multi-wire deck, against a second walk (`test_a_multi_wire_deck_matches_a_brute_force_resample`)

The deck has a fed wire of two edges with unequal per-edge counts, a parasite
joined to its end, and a parasite listed twice with the copy reversed (solved
once; the copy reads zero current). The far field is held against
`element_currents(subdiv=64)`, which reaches the same current through a
different walk (`wire_knots` at subdiv 64) with none of `far_elements`' index
algebra.

| | integral vs subdiv-64 | trapezoid vs subdiv-64 |
|---|---|---|
| bs2 | 7.3e-7 | 3.0e-3 |
| sinusoidal | 7.7e-7 | 3.2e-3 |

The 7e-7 is the subdiv-64 midpoint rule's own error, about (kh/64)².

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

The 5e-9 does not move with N or with the sphere's quadrature (24, 48 or
96 points). It is not the constants' rounding (they are exact to 1e-16). It
is the thin-wire kernel's radius term over a small floor
(`test_the_power_residual_is_the_thin_wire_radius_term`):

| a | average gain − 1 |
|---|---|
| 1 mm | 5.0e-9 |
| 0.1 mm | 7.2e-10 |
| 0.01 mm | 6.8e-10 |

Above the 6.8e-10 floor, which does not move with a, the residual scales as
a²: about 0.8 (ka)²/4. The floor's source is not established here. Sinusoidal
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
while the integral was briefly an opt-in switch on this branch (the
same arithmetic; squashed out of the history since). 310 runs printed a pattern.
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
| eznec_nec42/probes/p46_ga_arc (GA, 9 seg over 270°; NEC-4.2 prints 2.59) | 4.2 bs2 | −0.96 → 2.85 | ≤ 0.01 dB |
| same | 4.2 sinusoidal | −0.45 → 2.59 | 0.00 |
| razor_printout_3a/two_current_sources_cancel_1563 | NEC-5 bs2 | 1.18 → 2.40 | ≤ 0.01 dB |
| eznec_ld5_1082/synthetic_ld5 (4 seg) | 4.2 bs2 | 1.20 → 1.61 | 0.00 |
| transmitted_mixed/m8_pattern (buried) | 4.2 bs2 | −2.31 → −1.93 | 0.00 |
| eznec/decks/0082 n4pc loop over ground | NEC-5 bs2 | 7.06 → 7.18 | 0.00 |

The resample column replaces `far_elements` with
`element_currents(subdiv=64)`: the same current, integrated by brute force.
Every outlier's new pattern is that integral to the printed digit, so on
coarse decks, cancelling sources and buried wires the trapezoid was the
readout's error. That column is fidelity to the solved current, not
convergence.

p46_ga_arc has a licensed-engine witness. It is a 270° arc of 2.75 λ in 9
segments (0.31 λ each, so the far-field phase turns about 110° along one
segment). The NEC-4.2 capture `tests/fixtures/eznec_nec42/printouts/p46_ga_arc.out`
prints its maximum total gain as **2.59 dB** (θ 60°, φ 60°). The NEC-4.2
slot now prints 2.59 on sinusoidal, exactly, and 2.85 on bs2, at the same
direction. Before the change they printed −0.45 and −0.96. Outside the pattern rows, only AVERAGE POWER GAIN and the radiated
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
at 15 segments on an end-fed vertical. On that ladder the move is toward
bs2's own converged limit: the trapezoid is 0.24 dB from it and the
integral 0.013 dB. Under the working rule (bs2 is compared against its own
converged limit), that is the expected direction. The convergence claim is
for the ladders measured in oracle 3 (the dipoles and this vertical; not the
loop). Elsewhere the evidence is fidelity to the solved current (the
resample column) and the black-box rows.

## Cliffs: the medium per segment

NEC's RP 2 / RP 3 cliff model picks the reflecting medium per SEGMENT, at
the segment's own specular point (`_cliff_medium_2`). With four sources on a
segment, each source's own point could land on the other medium near the
crossing angle. So the mask reads the segment midpoint for all four
(`far_elements(segment_mids=True)` in Python, `FarCliff::seg_mid` in C++),
on the NEC-2 portal and the NEC-4.2 slot.

Every fixture deck with an RP 2 / RP 3 card, rendered per source and per
segment:

| deck (nec_portal unless named) | lines moved | example row: per source → per segment | nec2c |
|---|---|---|---|
| dipole_rp2_linear_cliff | 4 | 60°: 2.43 → 2.49 | 2.47 |
| dipole_rp3_circular_cliff | 6 | 60°: 2.43 → 2.49 | |
| dipole_rp2_cliff_on_the_gn_card | 4 | | |
| dipole_rp3_cliff_sommerfeld | 6 | | |
| mininec_vertical_rp3_clt | 6 | 80°: 4.43 → 4.20 | 4.19 |
| nec2c_gn0/g06_cliffs | 3 | 70°: −8.02 → −8.00 | |
| mininec_vertical_rp3_ch, mininec_vertical_rp3_cliff_at_zero | 0 | | |

Per source moved 6 of the 8 decks away from nec2c's printed rows; per segment
puts them back. The NEC-4.2 slot's GD decks (its circular cliff) move no
line either way. No pattern golden carries a cliff, so the goldens are
unchanged by this.

## The Python readout: time and memory

Four sources per segment are four times the (direction, source) pairs. The
measurements below are from Rocketlake, a bs2 dipole in free space, the
readout alone (`far_elements` or `element_currents`, then `pattern_fields`),
with peak RSS. "Before the fix" is this branch with the chunks switched off
and the caps at their old values, which is the readout as the default-path
commit f2a9033b left it. "After" adds direction chunks and caches sized by segment.
Wall times on a shared machine vary by about 2× between runs; the ratios
hold.

| case | trapezoid | integral, before the fix | integral, after |
|---|---|---|---|
| RP 0 37 73, 400 seg, 1 readout | 0.03 s, 126 MB | 0.12 s, 240 MB | 0.12 s, 273 MB |
| same, 4 runs at one k (SimNEC multi-run) | 0.06 s | 0.46 s (cache missed) | 0.23 s (cache hits) |
| same, a 5-step FR sweep | 0.13 s, 190 MB | 0.58 s, 240 MB | 0.53 s, 536 MB |
| RP 0 37 73, 2000 seg, 4 runs | 0.29–0.59 s, 372 MB | 2.26 s, 905 MB | 1.12 s, 681 MB |
| 1° full sphere (65,341 directions), 2000 seg | 3.5 s, 5.1 GB | **killed at 14 GB** | 14.2 s, 1.5 GB |

The trapezoid row of the last case is 1.7 GB after the fix too, because the
chunks apply to every family. The fix has two parts:

- **Chunks.** A grid past `_FAR_CHUNK_ELEMENTS` (16M) pairs is read out in
  theta-row chunks, and phi-column chunks inside a row that is still too
  large. Each direction's sums read only its own row of each array, so the
  answer is the whole grid's to the bit (`test_a_chunked_readout_is_the_whole_one`:
  free, pec, refl, buried). Under a cliff mode the mask product does not keep
  that (it moves 1e-17), so cliff grids are not chunked.
- **Caches.** The #1395 phase and dot caches are capped by segment
  (`× FAR_GAUSS_POINTS`), so a deck they kept before is kept still, at four
  times the bytes: up to 256 MB a phase array, four entries.

Time is still 3–4× the trapezoid's on a cold readout; that is the four
sources. The C++ readout loops per direction and holds no grid, so it has no
memory problem; its time also grows about 4×.

## Executables: parity

The C++ far-field readout does the same arithmetic. `far_gauss_elements`
(`_nec5_printout_core.cpp`) samples each basis' `CurrentSampler` at the same
four points with the same constants, and three call sites use it when the
engine reports `far_integrates`:

- the NEC-5 printout (nec5-bs2; nec5-razor2p reports false);
- the NEC-4.2 slot `pattern()` (nec42-bs2, nec42-sinusoidal);
- the NEC-2 portal's `PortalSolve::far_elements` (nec2c-sinusoidal).

The C++ halves a feed_break segment as Python does, with the same
`k - i - 1` (`far_halved_of`). Two places read it: the NEC-5 seam's
`SplineSampler::halved` and the NEC-4.2 bs2 engine's `far_halved`, through
`EngineSampler`. The first rework missed the second. The nec42-bs2
executable's `test_feed_break_answers_as_the_launcher` caught it (2 decks),
and it now passes. The NEC-4.2 `pattern()` and `PortalSolve::far_elements`
decide integral or trapezoid before building either, so the trapezoid's
knot-count decline cannot pre-empt the integral.

Measured on Rocketlake (avx2), with the four no-Python executables built
from this branch (re-run after the review fixes):

| gate | result |
|---|---|
| `nec4_run_compare.py`, in-process C++ vs Python, sinusoidal, 64 corpus dirs | 841 printed, 0 mismatches |
| the same, bs2 | 839 printed, 0 mismatches |
| `test_standalone_nopython.py`, nec5-bs2 exe vs launcher | 123 passed, 8 skipped (razor2p-only) |
| `test_standalone_nec42.py`, nec42-sinusoidal exe vs launcher | 1282 passed, 6 skipped |
| `test_standalone_nec42.py`, nec42-bs2 exe vs launcher | 1277 passed, 11 skipped |
| `test_standalone_nec2c.py`, nec2c-sinusoidal exe vs launcher | 191 passed |
| nec5-bs2 exe vs launcher, every RP deck of the nightly corpus (line 2 and timing masked) | 198 of 198 byte-equal |

The same numbers held after the review's fixes: 841 and 839 printed with 0
mismatches, and 123 / 1282 / 1277 / 191 passed with the skips above. The
nec2c-sinusoidal gate covers the NEC-2 portal's cliff decks (the C++
per-segment mask), and the nec42-bs2 gate covers the feed_break decks.
198 of 198 were byte-equal.

## Do the gates see the old path?

Measured by forcing the trapezoid, rather than by running on origin/main.
On main `far_elements` does not exist, so a test there errors rather than
failing on the arithmetic.

- **Python** (`far_elements` forced to the trapezoid by a pytest plugin):
  20 of the 21 tests in `tests/test_far_segment_integral_1664.py` fail. The
  one that passes is `test_the_constants_are_legendres`, which cannot see
  the path. `test_bs1_keeps_the_trapezoid_at_the_seam` fails under the
  plugin only because the plugin also overrides its own forced-integral arm.
  On the real old path it would pass, as it should: bs1 IS the trapezoid.
  The chunked-readout test, added after this count, is about the readout,
  not the path. These tests render through the Python slots.
- **C++** (the three `far_integrates` overrides forced to false, the
  extension rebuilt, the full suite run): **66 tests fail**, all of them
  C++ == Python parity gates:

  | test file | failures |
  |---|---|
  | `test_bspline_nec4_printout.py` | 27 |
  | `test_nec4_run_core.py` | 26 |
  | `test_razor_core_standalone.py` | 5 |
  | `test_feed_break_cxx_2407.py` | 4 |
  | `test_ex0_zero_volts_2412.py` | 2 |
  | `test_nec42_rp_normalized_gain.py` | 2 |

  The executables' gates (exe vs launcher) were not re-run with the forcing.
  They compare the same C++ against the same Python, so they would fail the
  same way; that is inferred, not measured.

## Front ends

antennaknobs' own pattern (`MomwireEngine._segment_dipoles`) builds its own
trapezoid from `currents_at_knots` and never reads `far_elements`, so the
hosted app's pattern does not move with this change. The AK follow-up is to
read `sim.far_elements(coeffs)`.
