# momwire#1659, NEC-4.2 slot: buried NE/NH — plan and registered predictions

Registered 2026-12-02 before the gate and black-box runs below. One smoke run
came first and is declared here rather than hidden: the d1 buried dipole
through the patched slot against the committed main-pre NEC-4.2 printout
(`tests/fixtures/near_buried_1653/d1_buried_dipole.nec42.out`) read E
medians 0.9-1.8 %, H 3-7 % (bs2 and sinusoidal). d1 is therefore NOT a
prediction below.

## What is built

The NEC-4.2 slot's `_near_field` (`dropin/nec5/_nec4.py`) calls the same
`_near_readout.near_field_at` the NEC-5 seam calls, now with
`counts=element_counts(solver)` and `subdiv=NEAR_FIELD_SUBDIV`, so a deck
with a buried wire or a point in the soil enters #1657's four-regime
composition (`_near_buried`: REMAINDER for above/above and below/below,
WHOLE transmitted for the two crossing regimes, the crossing fill's
contour kernels, the sides rule). No second pipeline. The portal's
refusal helper gains `buried=True`, which leaves only the contact cell.

Basis per deck class (the slot's roster is `NEC2_BASES`; default `bs2`):

| deck class | bs2 (default) | sinusoidal |
|---|---|---|
| wholly buried | served | served |
| detached (above + buried, no crossing node) | served | served |
| crossing node, 2 members | served | served (#1223 stage 2) |
| crossing hub, > 2 members | served | refused at the SOLVE by name (not a near-field refusal) |

## Predictions

P1. Local `nec42cl` (owner's build, sha256 45aa01c9…) reproduces the committed
main-pre printouts' near-field numbers to print precision on d1-d4
(same engine family). Miss if any table median > 1e-4.

P2. NEC-4.2 slot vs `nec42cl`, per-table median of |ΔE|/|E| (vector):
  - d2 (detached screen), d3 (2-member crossing): E ≤ 3 %, H ≤ 8 %, and a
    near-uniform magnitude ratio tracking |I_feed| ratio within 1 %.
  - d4 (9-member slant, bs2 only): ≤ 5 % (crossing-node current gap, as in
    #1657's NEC-5 comparison where it was a uniform 1.3-2.1 %).
  - r22b, e5, e6: E ≤ 3 %, H ≤ 8 %.
  The size is set by the SOLVE gap (NEC-4.2 Z differs from NEC-5 and from
  momwire on every buried deck, see the #1653 README), not the readout.

P3. Internal oracle: NEC-4.2 slot bs2 (`.nec42.nec`) vs the NEC-5 seam bs2
(`.nec5.nec`), same deck geometry: where the two routes' Z agree to < 0.1 %,
every near table agrees to < 1e-3 median (same readout function, same
solver); where Z differs (feed / EK convention between the dialects), the
tables differ by the same relative amount, uniformly.

P4. Physics gates through the slot (bs2 and sinusoidal, d1 / d2 / r22b):
  - continuity at z = ±1e-5 m: tangential E and normal ε̃E_z jumps
    ≤ 1e-3, H ≤ 2e-3 (the #1657 floors were 5e-5 / 2.4e-4 / 8.7e-4);
  - the above/above route unchanged: the existing NEC-4.2 golden printouts
    and `test_eznec_nec42_*` pass byte for byte;
  - reciprocity and the far-zone limit are properties of the shared readout
    already gated in #1657 (`test_near_buried_1653.py`); through this slot
    they are re-checked on the sinusoidal basis only (bs2 is #1657's), with
    reciprocity ≤ 1e-4 at subdiv 8 and far-zone ≤ 3e-2 at 23 λ.

P5. The C++ NEC-4.2 standalone (`momwire-nec42-sinusoidal-standalone`,
and its bs2 sibling) on a buried NE deck: it must NOT print the old
refusal now that the launcher serves a table. Predicted before the change:
it prints the old refusal (a Refusal, not a decline) — a byte mismatch
against the launcher that must be fixed by turning that Refusal into a
decline.

## Gates still needing the NEC-5 near-field box

`exe/nec5-ripplefix` (Haswell, off limits today). `~/bin/nec5-licensed` is
used for Z only.

## Results (2026-12-02)

Tables: per-table median of |ΔE|/|E| per point (vector), `compare_tables.py`.
Printouts of the invented decks from `nec42cl` are in `nec42cl/`; the #1653
decks' are the committed `tests/fixtures/near_buried_1653/*.nec42.out`.

**P1 held.** Local `nec42cl` = committed main-pre printouts: every near
table identical (medians 0; the R = 300 m table ≤ 2.3e-14), Z identical.

**P2, slot vs nec42cl** (E above / E in soil / H above / H in soil):

| deck | basis | ΔZ/Z | E above | E soil | H above | H soil |
|---|---|---|---|---|---|---|
| d1 buried dipole | bs2 | 1.4e-2 | 9.8e-3 – 1.6e-2 | 9.2e-3 – 1.8e-2 | 7.5e-2 | 3.1e-2 |
| d1 | sinusoidal | 7.2e-3 | 8.6e-3 – 1.2e-2 | 8.4e-3 – 1.6e-2 | 7.2e-2 | 3.0e-2 |
| d2 detached screen | bs2 | **1.7e-1** | 3.9e-2 – 4.5e-2 | 4.1e-2 – 5.9e-2 | 4.7e-2 | 9.2e-2 |
| d2 | sinusoidal | 1.7e-3 | 1.5e-3 – 4.8e-3 | 1.8e-3 – 1.1e-2 | 2.8e-3 | 3.6e-2 |
| d3 hub (2-member crossing) | bs2 | 2.0e-2 | 1.6e-2 – 2.0e-2 | 1.9e-2 – 2.0e-2 | 2.1e-2 | 4.9e-2 |
| d3 | sinusoidal | 1.1e-2 | 1.1e-2 – 1.5e-2 | 1.2e-2 – 1.9e-2 | 1.2e-2 | 3.2e-2 |
| d4 slant (9-member) | bs2 | 2.5e-2 | 2.5e-2 – 2.9e-2 | 2.6e-2 – 3.3e-2 | 2.6e-2 | 3.0e-2 |
| d4 | sinusoidal | refused at the solve (9 members), by name | | | | |
| e5 sphere through soil | bs2 / sin | 8.7e-3 / 6.8e-3 | 1.3e-2 / 1.0e-2 (NE 1, θ 0-180) | 1.6e-2 / 1.6e-2 | — | 2.3e-2 / 2.1e-2 |
| e6 detached, soil | bs2 / sin | 1.5e-2 / 2.6e-3 | 1.9e-2 / 3.5e-3 | 2.3e-2 / 9.8e-3 | — | **8.4e-2 / 9.1e-2** |
| r22b rod, soil | bs2 / sin | 1.9e-3 / 7.7e-4 | — | 5.1e-3 / 4.4e-3 | — | — |

Misses against P2:
- **bs2 on d2**: 4-6 % (E), 9 % (H in soil) against a ≤ 3 % / 8 % bar. The
  SOLVE misses, not the readout: bs2's Z is 17 % off NEC-4.2's on this deck
  (a feed in the bottom segment of a wire with an open end below it), where
  sinusoidal's is 0.17 % off and its tables then agree to 0.15-1.1 % (E).
- **H in the soil, e6 (8.4 % / 9.1 %), and H above on d1 (7.5 %)**, over
  the 8 % bar or near it on both bases, including sinusoidal on e6 whose Z
  agrees to 0.26 % and whose E agrees to 0.35-1 %. Evidence it is NEC-4.2's
  own H, not the readout: against NEC-5 ripplefix on d1 (committed
  printouts), NEC-4.2's H above the ground runs 5 % low (|H42|/|H5| median
  0.951) where its E does not (0.99), while this slot's H tracks NEC-5's
  with the same uniform factor as its E (4.0e-2 vs 4.4e-2, the Z gap).
  The readout's H itself is gated against NEC-5 at 5.4e-4 – 8.6e-4 (#1657).
  Settling it on e6 needs the NEC-5 near-field box (below).

**P3, internal oracle (NEC-4.2 slot bs2 vs NEC-5 seam bs2, `.nec42.nec` vs
`.nec5.nec`)**: untestable as registered. No deck has the two dialects'
Z within 0.1 % (d1 5.2e-2, d2 1.15, d3 2.0e-2, d4 2.0e-2): the dialects
solve different problems (NEC-4.2's centre-of-segment source, NEC-4.2's
own d1 Z is 6.4 % off NEC-5's). What holds is the second half: the tables
differ by a near-uniform factor per deck (d3: |a|/|b| 1.0096-1.0098 on all
nine tables; d4: 1.0085-1.0091; d2: 0.548-0.554), as a different current
read through one readout must.

**P4 held.** Sinusoidal readout gates (now in test_near_buried_1653.py):
continuity 2.6e-5 / 1.2e-4 / 2.3e-4 (buried source), 4.0e-5 / 7.7e-5 /
4.7e-4 (above), crossing hub 5.0e-5 / 2.4e-4 / 8.7e-4; reciprocity 7.0e-5 /
1.8e-5 / 4.4e-6 at subdiv 4 / 8 / 16; far-zone 2.4e-2 / 5.9e-3 at 23 / 93
λ; resampling 5.0e-3 → 7.0e-4 → 1.8e-4 (E). Above/above unchanged: the
NEC-4.2 golden printout suites pass unchanged.

**P5 held** (with a premise correction). Before the change both C++ copies
(sinusoidal and bs2) printed the Python slot's refusal for a buried deck's
NE; they now DECLINE ("not served by this build" from the standalone, a
fallback to Python from the hybrid). They still SOLVE buried decks (r22 rod
and d1: Z equal to the Python slot's), so "the standalone declines buried
decks" is no longer true since #1607 B6a/B6b; only their near field
declines.

## Gates still needing the NEC-5 near-field box (exe/nec5-ripplefix)

- e5, e6, r22b (and d3/d4 through the NEC-4.2 slot) against NEC-5's own
  tables, to settle whether the H-in-soil gap to NEC-4.2 (e6: 8-9 %) is
  NEC-4.2's.
- A sinusoidal-basis G6: no NEC-5 dialect deck serves sinusoidal (NEC-5
  drives at knots), so this needs the `.nec42.nec` geometry re-fed at knots.

## Round 2 (registered 2026-12-02, before the NEC-5 runs)

The NEC-5 near-field box is available (Haswell, `exe/nec5-ripplefix`, sha256
4f27b568…). Decks: `decks/*.nec5.nec` (the NEC-5 dialect of e5, e6, r22b:
`GE -1 0`, `GN 0 … 1.0 0.0 NOFILE`, cards otherwise unchanged).

The question: is the H gap to NEC-4.2 (d1 above 7.5 %, e6 in soil 8-9 %)
NEC-4.2's? The measure that separates a solve gap from an H-readout gap is
the per-table median magnitude ratio |F_a|/|F_b|: a current difference
moves E and H tables by the same factor, an H-readout difference moves the
H tables alone. Define δ = (H-table ratio) − (E-table ratio at the same z).

Q1. razor2p through the NEC-5 seam vs nec5-ripplefix on e5, e6, r22b: where
    Z agrees to ≤ 0.1 %, every table's median ≤ 3e-3 (as #1657's d1/d2).
Q2. NEC-4.2 (nec42cl) vs NEC-5: |δ| ≥ 3e-2 on d1 at z = +1 and on e6 in the
    soil — NEC-4.2's H departs from its own E's agreement with NEC-5.
Q3. The NEC-4.2 slot (bs2 and sinusoidal) vs NEC-5 on the same geometry:
    |δ| ≤ 1e-2 on every deck — the slot's H moves with its E.
If Q2 and Q3 hold, the H gap is NEC-4.2's; if Q2 fails, it is not settled
and the gap is reported as unexplained.
Q4. d3/d4 through the slot vs NEC-5: a uniform factor per deck (spread of
    per-table ratios ≤ 1e-2), H tables included.

### Round 2 results

NEC-5 printouts: `nec5ripplefix/` (Haswell, OMP_NUM_THREADS=1, one fresh
directory per deck). Ratio = per-table median |F_a|/|F_b|; δ as registered.

**Q1 held.** razor2p through the NEC-5 seam vs NEC-5: e5 (ΔZ 3.9e-4) medians
2.7e-4 / 6.9e-4 (H in soil) / 5.4e-4; e6 (ΔZ 1.2e-4) 6.3e-4 / 1.1e-3 (H in
soil) / 4.2e-4. r22b (ΔZ 3.7e-3, outside the Z condition) 4.0e-3. The
readout's H in the soil is right on e6's own geometry.

**Q3 held.** The slot vs NEC-5, δ: d1 z = +1 bs2 −0.006 / sinusoidal
−0.006; e6 in soil bs2 +0.004 / sinusoidal +0.004.

**Q2: held on d1, missed on e6 as registered.** NEC-4.2 vs NEC-5, δ: d1 z = +1
−0.041 (E 0.992, H 0.951); e6 in soil −0.009 (E 1.112, H 1.103), under the
3e-2 bar. The magnitude ratio was the wrong measure for e6: post hoc (not
registered), fitting one complex factor per table (`compare_tables.py --fit`):

| e6, in soil | E factor | H factor | H residual |
|---|---|---|---|
| slot sinusoidal vs NEC-5 | 1.109 ∠ −9.26° | 1.109 ∠ −9.23° | 5.2e-3 |
| NEC-4.2 vs NEC-5 | 1.105 ∠ −8.99° | 1.091 ∠ −13.86° | 3.3e-2 |
| slot sinusoidal vs NEC-4.2 | 1.003 ∠ −0.26° | 1.015 ∠ +4.63° | 3.4e-2 |

The slot's E and H take one factor against NEC-5 (a solve gap, the two
dialects' Z differing 18 %); NEC-4.2's H takes 4.9° and 1.3 % more than
its own E. With the slot's E agreeing with NEC-4.2's to 0.3 % in the same
soil, the e6 H gap is NEC-4.2's H reading. d1 above reads the same way by
the registered measure. Verdict: the H gap to NEC-4.2 is NEC-4.2's, on
both decks; the e6 half rests on the post-hoc factor fit.

**Q4 held.** d3/d4 through the slot vs NEC-5, spread of per-table ratios:
d3 bs2 1.0273-1.0298, d3 sinusoidal 1.0240-1.0265, d4 bs2 1.0257-1.0279,
H tables inside the same band (spread ≤ 2.5e-3).

Not done: the sinusoidal-vs-NEC-5 check on decks re-fed at knots.

## The NEC-2 launcher half (2026-12-02)

The portal's `near_field_values` makes the same `near_field_at` call, with
`counts`/`subdiv`; `_refuse_finite_ground_near_field` is now the contact
cell alone, for both doors. The C++ run half declines both doors' buried
near fields. No black box exists (nec2c does not model buried wires), so the
gates are:

- the NEC-4.2 slot's tables on the same deck, per NE/NH card (the portal
  prints one table per run), `GN 2` without `NOFILE`: bs2 (the portal's
  default) identical to the printed digits on d1 (8 tables), e5 (2),
  r22b (1); e6, with an above-ground wire, 1e-4 (median), which is the
  NEC-4.2 dialect's extended kernel on that wire (Z 44.355-25.630j vs
  44.3545-25.6334j). Sinusoidal identical on d1, e6 and r22b. The portal
  refuses `NE 1` (spherical) by name, as before.
- continuity through the portal's printout, 10 µm either side of z = 0:
  tangential E 1.4e-4, normal D 3.2e-5 (the printout's resolution).
- reciprocity, convergence and the far-zone limit are the shared readout's,
  gated on bs2, razor2p and sinusoidal in test_near_buried_1653.py.
- above/above: the portal's golden and differential suites pass unchanged.
