# momwire#2418 fix: bs2's exact kernel on buried wires, "auto" from the gap estimate

The study (`scratch/2418-node-gap/`) found the cause: at a C0 gap (a node gap,
the NEC-5 seam's spelling of every bs2 node feed) the reduced thin-wire kernel
puts an excess shunt susceptance dB = w |eps| a f(h/a) on the gap's two
segments, f a function of h/a alone. In a dielectric soil |Z| w |eps| a is ~37
times its free-space size. The exact ring kernel removes it, but it refused
buried wires and "auto" engaged only below 3 radii.

All decks here are invented. Run on Haswell (i7-4770K, avx2) in slot `sh-12`
at branch `fix/2418-exact-kernel-buried`. NEC-5 is licensed NEC-5
(`nec5-ripplefix`, sha256 4f27b568...e255b), run as a black box, one deck per
fresh directory, `OMP_NUM_THREADS=1`; numbers only.

## P1: the buried pairs at Re(k_m)

`probe_rek.py` -> `rek_160.jsonl`, `rek_sweep.jsonl`. The shipped route
(the correction at Re(k_m)) against the same correction at the complex k_m
itself (the numpy ring kernel run at complex k), on the buried split dipole,
sigma 0 to 2 S/m, a 0.5 and 2 mm:

- sigma = 0 (k_m real): the two agree to 2.5e-15 and 3.1e-14, so the routes
  are the same code where they should be.
- lossy: |dZ|/|Z| is 0.23-0.50 of the bound k_i |k_m| a^2 that
  `_exact_kernel_seam.below_kernel_wavenumber` derives, over every row
  (e.g. sigma 0.005, a 0.5 mm, n = 160: 6.4e-7 against 1.48e-6; sigma 2,
  a 2 mm: 2.9e-3 against 1.27e-2).

## P2: the estimate, and f(h/a)

- `probe_f.py` -> `f_main.jsonl`: f(h/a) = (B_kernel - B_exact)/(w eps a) in
  a homogeneous medium, for the reduced and the extended kernel. It collapses
  on h/a for the large-|Z| cases; the reduced-kernel table is
  `_exact_kernel_seam.GAP_EXCESS_REDUCED`.
- `f_buried.py` -> `f_buried.txt`: the same f measured on the BURIED ladders
  (bs2, exact off vs on) against that homogeneous table. At 300 MHz it is
  0.82-0.99 of the table (0.95 at h/a 3.1, 0.99 at 1.6): the buried excess IS
  the homogeneous one with eps -> |eps_m|. At 7.15 MHz (tan d = 0.97) it is
  ~0.5 of it: the excess admittance is j w eps_c a f and |eps_c| over-counts
  its imaginary part there, so the estimate is conservative.
- `probe_goldens.py` -> `goldens_main.jsonl`: on main, every free-space golden
  with exact forced on, and the gap estimate with the true |Z|. Forcing the
  exact kernel moves every golden by 1e-6 to 2.6e-3 (the whole-wire kernel
  effect, not the gap). The gap estimate on EXTENDED-kernel free-space gaps
  reaches 7.3e-5 (0028), 6.2e-5, 5.5e-5, 2e-5, 1.2-1.3e-5: a five-figure
  threshold applied there would flip ~7 free-space goldens. So the estimate
  reads reduced-kernel gaps only (buried, or `extended_kernel=False`); a gap
  under the extended kernel keeps the 3-radii rule and no free-space decision
  changes. Proxy |Z| <= 10 eta_m, so est = 10 |k a| f(h/a), threshold 5e-6.

## The ladders

`probe_ladder_fix.py` / `run_all.sh` -> `ladders.jsonl`; NEC-5:
`../2418-node-gap/oracle_nec5.tsv` (300 MHz), `oracle_nec5_715.tsv`
(7.15 MHz, decks from `gen_oracle_decks.py`, run 2026-12-18).

R has no mesh limit on a gap-fed buried deck, and neither has G: a C0 gap in
a lossy soil adds j w eps_c C = jB_g (1 - j tan d) for ANY gap capacitance C,
the delta gap's own included, which grows without limit as h -> 0 in every
engine. Q = G - tan d * B = Re(Y (1 + j tan d)) does not see it.
`gap_invariant.py` -> `gap_invariant.txt`:

```
b300 (0.5 m, 1 m deep, 13 / 0.005, 299.79 MHz, a 0.5 mm): Q (mS)
  n/half         5       10       20       40       80      160      320      640     1280
  NEC-5    7.11518  4.17303  3.79478  3.70205  3.67001  3.65515  3.64662  3.64317  3.64067
  bs1      4.56642  3.84792  3.70485  3.66658  3.65200  3.64341  3.63646  3.62996
  bs2 off  3.67317  3.66179  3.65471  3.64804  3.64207  3.63656  3.63124
  bs2 auto 3.67958  3.66447  3.65709  3.65104  3.64629  3.64282  3.64065  3.63951
  razor2p  7.11472  4.17195  3.79330  3.70016  3.66727  3.65067  3.63976  3.63145
b715 (10 m, 1 m deep, same soil, 7.15 MHz, a 1 mm): Q (mS)
  NEC-5    5.50539  5.56282  5.57472  5.57588  5.57531  5.57462  5.57434
  bs1      5.69118  5.61328  5.58661  5.57801  5.57527  5.57435  5.57400
  bs2 off  5.58106  5.57554  5.57449  5.57417  5.57400  5.57388  5.57378
  bs2 auto 5.58197  5.57576  5.57455  5.57420  5.57402  5.57390  5.57381
  razor2p  5.50429  5.56268  5.57463  5.57580  5.57525  5.57468  5.57428
```

- b300, the issue's deck. bs2 auto (= exact True, bit for bit at every n)
  converges: steps 4.75, 3.47, 2.17, 1.14 uS a halving (ratio 0.73, 0.63,
  0.52), Aitken limit 3.6383 mS. bs2 off does not: 5.98, 5.51, 5.32 uS, no
  shrinking, which is the excess. NEC-5 converges more slowly (ratio 0.72 at
  its finest rungs), Aitken over 320/640/1280 3.634 mS, 0.12 % from bs2's;
  razor2p and bs1 have not converged by 640 (razor2p tracks NEC-5 rung by
  rung to 0.1 % through n = 160, its twin, and then falls away).
- Z at the issue mesh (n = 160, h/a 3.125): bs2 off 258.52 - j62.15, bs2 auto
  271.08 - j27.50, NEC-5 273.45 + j10.03, razor2p 273.96 + j2.77, bs1
  273.22 - j15.59. G: 3.6568 / 3.6514 / 3.6520 / 3.6498 / 3.6482 mS. At
  n = 320 (h/a 1.6) bs2 off had collapsed to 166.47 - j131.52; auto reads
  264.34 - j49.20.
- b715: every engine agrees on Q to 1e-4 by n = 80 (limit ~5.5738 mS), and
  bs2's off and auto differ by <= 1.6e-4 at n = 5, 7e-6 by n = 80. "auto"
  engages at every rung there (estimate 2.3e-4 to 3.8e-3): |dZ|/|Z| 1.6e-4 at
  n = 5 rising to 6.8e-4 at n = 320 (206.441 + j42.653 -> 206.491 + j42.788;
  NEC-5 207.00 + j44.22).
- fs300, the free-space control (the 0.5 m dipole, a 0.5 mm, extended
  kernel): "auto" is off at every rung down to h/a 3.1, bit-identical to
  exact off, and engages at h/a 1.56 on the old 3-radii rule, as on main.

Timing (b300, bs2, one solve, Haswell, load ~4): n = 160 off 0.81 s, auto
0.84 s; n = 320 off 1.34 s, auto 1.72 s. b715 n = 320: 1.33 -> 1.46 s.

## Who moves

`census_fixtures.py` -> `census_fixtures.jsonl`: every fixture deck through
the NEC-5 seam on bs2, before (main's two rules restored in-process) and
after; each deck whose printout differs, with its auto decision, estimate and
largest |dZ|/|Z|. 18 decks move, every one with buried wires: 16 whose
decision went False -> True (estimate 2.1e-4 to 1.9e-2) and the two mixed
#1619 decks already on (fat_hub, fat_slant), whose buried pairs are now
corrected too. |dZ|/|Z| 1.8e-5 to 2.6e-4 (largest:
razor_printout_crossing/buried_hub_base_source.nec). No free-space deck
moves. (echo_raises_nxq.nec is a refusal fixture and refuses both times.)

`hub8_ladder.py` -> `hub8_ladder.txt`: ab_hub8, the one golden that moved
(stable corpus), on a feed-held ladder n = 10/30/90/270: the move grows
8.2e-5 -> 4.3e-4 as h/a falls, and Q moves by under 2e-5 at every rung,
inside its mesh error (8.07 -> 8.74 mS).

## Tests the fix moved

- `tests/test_touching_image_pairs_2367.py`: the slant deck's quadrature
  limit, re-measured with "auto" now on (`slant_limit.py` ->
  `slant_limit.txt`: 128/256/384 agree to 1e-9; base 8 is 4e-9 off).
- `tests/test_exact_kernel_advisories_1412.py`,
  `tests/test_short_segment_advisory_1378.py`: ShortSegments is silent where
  the exact kernel runs, and on bs2 it now runs on buried wires; a gap on a
  buried wire takes the exact-kernel GapMeshFloor text.
- The C++ stages test hook (`bspline_buried_stages`) takes the buried pass
  as the printout does, so tests 1517 and 2222 still compare like for like.
