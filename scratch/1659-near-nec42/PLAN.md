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
