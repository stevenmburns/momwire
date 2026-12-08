# momwire#2238: `partial_rotational_symmetry`

Rocketlake (16 threads, runs pinned to 8), branch
`feat/partial-rotsym-2238` from `c96cc3fa`. Every deck here is invented
(`../2238-ground/decks.py`, the step-3 decks).

## Why the split missed dense by 1e-6 on a buried vertical

The split reads Z(R_s, T) for s != 0 as Z(T, R_s) transposed. The bs2 fill
regularises each OBSERVER row with its own wire's conductor radius
(`bspline.py`, "Per-wire radius"), and a jacket enters per observer too, so
Z(i, j) != Z(j, i) wherever wires i and j differ in either. A mast thicker
than its radials makes Z(R, T) a different matrix from Z(T, R)^T, and the
split then solves that other matrix. The harmonic and mirror routes read
every block through a rotation or a reflection, which carries each wire's
radius with it, so they agree with dense on the same deck.

How it was found: with the crossing fill's ACA off, dense, the harmonic
route and the mirror route agreed to roundoff and the split still missed,
so the ACA was not the cause. Bisecting Z: the split's compact rows equal
the dense rows to roundoff and Z_RR is block-circulant to roundoff, but the
dense Z is not symmetric, and every asymmetric wire pair is a pair of
different radii (touching pairs worst, far pairs small but non-zero;
same-radius pairs at roundoff). Substituting only Z(T, R_s)^T for
Z(R_s, T) into the dense solve reproduces the split's Z_in to roundoff.

`probe_radius.py` (`radius.jsonl`) reproduces it on `decks.measuring` at
fine 0.5, the mast and head given R x a radius the radials do not have.
`read only` is the dense Z_in with just the transpose read substituted,
`split` the split route against dense; N = 8 and 16 agree to two digits.

| ground | T radius / R radius | asym R x T (of max Z) | read only | split |
|---|---|---|---|---|
| free | 1 | 2e-16 | 2e-16 | 2e-13 |
| free | 1.5 | 6.7e-5 | 1.2e-6 | 1.2e-6 |
| free | 12.7 | 5.3e-3 | 1.4e-4 | 1.4e-4 |
| over | 1.5 | 6.7e-5 | 1.1e-6 | 1.1e-6 |
| over | 12.7 | 5.3e-3 | 1.3e-4 | 1.3e-4 |
| buried | 1.5 | 3.8e-5 | 3.8e-6 | 3.8e-6 |
| buried | 12.7 | 7.9e-4 | 1.4e-4 | 1.4e-4 |
| any | a jacket on T only | 6e-5 to 1.3e-4 | 2.1e-6 to 7.2e-6 | the same |
| any | a conductivity on T only | 2e-16 | 2e-15 | 1e-12 |

It grows with the radius ratio and has no useful bound, so it is a defect,
not an approximation: the split now refuses a deck whose R and T do not
carry one radius and one jacket (`_substructure._check_reciprocal`), and the
switch takes another reading (the mirror group on the decks below).

## The switch

`partial_rotational_symmetry` (keyword, and
`MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY`): the sector route with all three
readings offered, the smallest fill taken, a tie to the harmonic reading,
then the split, then the mirror group (`_rotational_symmetry.select`). The
setting rides on the solver (`_rotational_readings`), never on the module
switches, and the sector-map cache keys it.

## Gate 1: switch off is byte-identical

- `../2238-ground/probe_bytes.py off` on the base commit (a worktree of
  `c96cc3fa` with this build's extensions; no C++ changed) and on the
  branch: 52 of 52 lines identical.
- `probe_corpus.py` over `tests/fixtures/nec_portal` (71 decks), bs2 and
  sinusoidal, no variable and `MOMWIRE_X_ROTATIONAL_SYMMETRY=1`
  (`run_corpus.sh`, `corpus/`): base against branch, 71 of 71 identical in
  every one of the four runs (Y and coefficients by sha256; 3 decks taken by
  the harmonic route in each family).

## Gate 2: switch on equals dense (`probe_switch_agree.py`)

`agree.jsonl`, and `agree_force_dense.jsonl` with the crossing fill's ACA
off. Grounds free, PEC, refl-coef, Sommerfeld over, buried; N = 8, 16, 32;
the headed deck, a feed line off one side, an EZNEC-style far wire, and the
headed deck with mast and head at 1.5x the radials' radius ("mixed"). The
route counter is read across every solve; dense is built with both
switches off.

| | reading taken | worst dZ | worst dI |
|---|---|---|---|
| bs2 above ground (48 solves) | split N (mixed: C2v) | 2.4e-13 | 1.0e-11 |
| sinusoidal, headed, image and over | C2v | 5.1e-13 | 2.0e-10 |
| bs2 buried, split | split N | 3.0e-11 | 1.8e-10 |
| bs2 buried, mixed | C2v | 1.1e-10 | 7.4e-10 |
| bs2 buried, ACA off | | 2.3e-13 | |

Adversarial: a radial 1 mm longer is served as the moved deck (split
N = 2, the moved radial in T) and meets the moved deck's dense Z to 2.1e-13
over Sommerfeld and 2.2e-11 buried, against 1.9e-6 and 3.9e-7 from the
symmetric deck's; a head arm moved 1 mm off its plane goes to T (split
N = 8), 2.4e-13 / 5.0e-14. The decks symmetric only in a horizontal or a
30 deg tilted mirror are refused, free and over Sommerfeld.

Corpus, the switch on (`corpus/branch_partial_*.jsonl` against
`branch_dense_*`): 27 of 71 decks served (mostly C2v and Cs mirror groups
of dipoles and arrays, two splits), port admittance within 2.8e-12 (bs2) and
3.4e-11 (sinusoidal) of dense.

## Gate 4: timing (`probe_switch_perf.py`, `run_switch_perf.sh`, `perf.jsonl`)

N = 32 at measuring size (fine = 1), one solve per fresh process, the modes
interleaved, three rounds, medians; OMP and BLAS at 8 threads. "screen" has
no head (C_N whole: the harmonic route serves it), "head" is C2v, "mixed"
the headed deck at 1.5x mast radius, "feed" a feed line off one side. Warm =
a second solve of the same solver.

| ground | deck | mode | reading | cold s | warm s | fill s | factor s | peak RSS MB |
|---|---|---|---|---|---|---|---|---|
| over | screen | dense | | 0.63 | 0.51 | 0.48 | 0.025 | 429 |
| over | screen | rotational_symmetry | harmonic N=32 | 0.064 | 0.036 | 0.034 | 0.000 | 110 |
| over | screen | partial | split N=32 | 0.073 | 0.041 | 0.033 | 0.003 | 114 |
| over | head | dense | | 0.69 | 0.60 | 0.56 | 0.030 | 443 |
| over | head | partial | split N=32 | 0.15 | 0.10 | 0.086 | 0.006 | 174 |
| over | mixed | dense | | 0.76 | 0.66 | 0.62 | 0.030 | 680 |
| over | mixed | partial | C2v | 0.33 | 0.29 | 0.26 | 0.004 | 305 |
| over | feed | dense | | 0.72 | 0.63 | 0.58 | 0.035 | 450 |
| over | feed | partial | split N=32 | 0.18 | 0.15 | 0.12 | 0.008 | 173 |
| buried | screen | dense | | 6.36 | 5.95 | 5.90 | 0.042 | 507 |
| buried | screen | rotational_symmetry | harmonic N=32 | 5.65 | 5.46 | 5.45 | 0.000 | 417 |
| buried | screen | partial | split N=32 | 5.68 | 5.44 | 5.43 | 0.003 | 419 |
| buried | head | dense | | 7.23 | 6.89 | 6.83 | 0.052 | 506 |
| buried | head | partial | split N=32 | 6.66 | 6.44 | 6.42 | 0.007 | 442 |
| buried | mixed | dense | | 7.71 | 7.34 | 7.28 | 0.049 | 528 |
| buried | mixed | partial | C2v | 7.50 | 7.26 | 7.22 | 0.004 | 501 |
| buried | feed | dense | | 10.33 | 10.02 | 9.95 | 0.056 | 718 |
| buried | feed | partial | split N=32 | 9.75 | 9.62 | 9.59 | 0.009 | 680 |

- Over the ground the switch pays as the routes did in step 3: 4.3x to 5.8x
  faster warm than dense where the split serves, 2.3x where the mirror group
  does (the mixed-radius deck). The "screen / partial" rows were measured
  when a tie went to the split: there it cost 14 % over the harmonic route
  warm (0.041 against 0.036 s, the split factoring every harmonic where the
  harmonic route factors one). A tie now goes to the harmonic reading, so a
  whole screen under the switch takes the harmonic route (the
  "rotational_symmetry" rows).
- Buried, 1 % to 8 % (step 3's finding: the cross family's tables cost the
  same whatever rows are filled).
