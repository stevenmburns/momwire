# momwire#2238 step 2: the sub-structure split

## 2026-12-05: Python, free space, bs2

Skylake (8 cores, 46 GB), branch `feat/substructure-2238` on `902b1035`.
Every deck is invented (`decks.py`).

### What it is

`src/momwire/_substructure.py`. A deck is split into R, a C_N-invariant
sub-structure about a vertical axis, and T, every other wire. Z_RR is
block-circulant in free space, so one block row of it is filled and
factorised as N harmonic blocks of one sector's size (m). T is eliminated
through S = Z_TT - sum_h W_h Lambda_h^-1 Z_hat(R,T)_h. Junction constraints
go through the multiplier step on that inverse, with every harmonic
available, so a hub shared by R and T needs no special case.

The fill is one row-compact call: sector 0's rows of R plus every row of T,
against every source. Z(R_s, T) for s != 0 is read as Z(T, R_s)^T. The
Galerkin Z is symmetric, and the one block the fill computes both ways,
Z(R_0, T) against Z(T, R_0)^T, differs by at most 1.8e-15 relative on every
deck below.

The switch is `_substructure.SUBSTRUCTURE`, with the same shape as step 1's
`MIRRORS`. "off" is the default, and no deck reads differently. "fallback"
reads the split only where the rotation reading cannot partition the wires
and no mirror group serves. "prefer" reads it first, which is a gate mode.
The split serves free space only; any ground is refused by name.

R is the reading that minimises the fill, R/N + T segments, with ties going
to the larger N. A reading whose T outweighs its R loses to one that does
not. On the headed deck that puts the radial field in R at its own N. C2
would also take in the head's two arms, and it fills more rows (84 against
37 at N = 16).

### Agreement against dense (`probe_agree.py`)

The decks are (a) `headed`, (b) `counterpoise`, (c) `hatted` with a C_N hat,
and (c4) `hatted` with a 4-wire hat. In every deck the radials are 20
segments (5 m), at wavelength 20 m. The dense solve is a solver built with
rotational_symmetry=False, and `RUNS` is checked across it. The columns:

- `dZ` is |dZ|/|Z| of compute_impedance.
- `dI` is max|dI|/max|I|.
- `dY` and `dX` are the same two quantities for compute_port_solution.
- `spread` is the transpose check above.

| deck | N | slope m | sectors | n | m | p | dZ | dI | dY | dX | spread |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a | 8 | 0.0 | 8 | 236 | 21 | 68 | 3.5e-14 | 9.7e-15 | 3.5e-14 | 9.7e-15 | 6.7e-16 |
| a | 8 | 1.5 | 8 | 236 | 21 | 68 | 2.2e-14 | 1.3e-13 | 2.2e-14 | 1.3e-13 | 8.1e-16 |
| a | 16 | 0.0 | 16 | 404 | 21 | 68 | 2.2e-14 | 9.4e-15 | 2.2e-14 | 9.4e-15 | 6.7e-16 |
| a | 16 | 1.5 | 16 | 404 | 21 | 68 | 5.2e-14 | 6.2e-14 | 5.2e-14 | 6.2e-14 | 8.1e-16 |
| a | 32 | 0.0 | 32 | 740 | 21 | 68 | 5.3e-14 | 2.2e-13 | 5.3e-14 | 2.2e-13 | 6.7e-16 |
| a | 32 | 1.5 | 32 | 740 | 21 | 68 | 7.0e-14 | 1.5e-13 | 7.0e-14 | 1.5e-13 | 8.1e-16 |
| b | 8 | 0.0 | 8 | 210 | 21 | 42 | 2.4e-13 | 2.4e-13 | 2.4e-13 | 2.4e-13 | 5.0e-16 |
| b | 8 | 1.5 | 8 | 210 | 21 | 42 | 1.0e-13 | 1.0e-13 | 1.0e-13 | 1.0e-13 | 4.4e-16 |
| b | 16 | 0.0 | 16 | 378 | 21 | 42 | 2.4e-13 | 2.4e-13 | 2.4e-13 | 2.4e-13 | 7.2e-16 |
| b | 16 | 1.5 | 16 | 378 | 21 | 42 | 1.2e-13 | 1.7e-13 | 1.2e-13 | 1.7e-13 | 5.1e-16 |
| b | 32 | 0.0 | 32 | 714 | 21 | 42 | 2.9e-13 | 5.0e-13 | 2.9e-13 | 5.0e-13 | 1.8e-15 |
| b | 32 | 1.5 | 32 | 714 | 21 | 42 | 1.1e-13 | 1.1e-13 | 1.1e-13 | 1.1e-13 | 1.3e-15 |
| c | 8 | 0.0 | 8 | 238 | 28 | 14 | 3.8e-14 | 1.4e-14 | 3.8e-14 | 1.4e-14 | 6.7e-16 |
| c | 8 | 1.5 | 8 | 238 | 28 | 14 | 2.0e-14 | 6.6e-14 | 2.0e-14 | 6.6e-14 | 7.4e-16 |
| c | 16 | 0.0 | 16 | 462 | 28 | 14 | 4.6e-14 | 1.3e-14 | 4.6e-14 | 1.3e-14 | 9.4e-16 |
| c | 16 | 1.5 | 16 | 462 | 28 | 14 | 4.5e-14 | 5.2e-14 | 4.5e-14 | 5.2e-14 | 9.4e-16 |
| c | 32 | 0.0 | 32 | 910 | 28 | 14 | 5.8e-14 | 4.8e-14 | 5.8e-14 | 4.8e-14 | 6.7e-16 |
| c | 32 | 1.5 | 32 | 910 | 28 | 14 | 4.6e-14 | 1.4e-13 | 4.6e-14 | 1.4e-13 | 7.4e-16 |
| c4 | 8 | 0.0 | 8 | 210 | 21 | 42 | 1.3e-14 | 1.2e-14 | 1.3e-14 | 1.2e-14 | 6.7e-16 |
| c4 | 8 | 1.5 | 8 | 210 | 21 | 42 | 2.2e-15 | 3.6e-14 | 2.3e-15 | 3.6e-14 | 8.1e-16 |
| c4 | 16 | 0.0 | 16 | 378 | 21 | 42 | 1.5e-14 | 9.9e-15 | 1.5e-14 | 9.9e-15 | 6.7e-16 |
| c4 | 16 | 1.5 | 16 | 378 | 21 | 42 | 2.7e-14 | 4.6e-14 | 2.7e-14 | 4.6e-14 | 8.1e-16 |
| c4 | 32 | 0.0 | 32 | 714 | 21 | 42 | 5.3e-15 | 1.2e-13 | 5.3e-15 | 1.2e-13 | 6.7e-16 |
| c4 | 32 | 1.5 | 32 | 714 | 21 | 42 | 2.4e-14 | 1.2e-13 | 2.4e-14 | 1.2e-13 | 8.1e-16 |

The worst cases are 2.9e-13 for Z and 5.0e-13 for the currents, against the
1e-10 bar. Decks c and c4 are C_N and C_4 as a whole, so the rotation
reading serves them, and they reach the split only under "prefer". On deck
c, R is the radials plus the hat (m = 28) and T is the mast.

### Speed and memory against dense (`probe_perf.py`, `run_perf.sh`)

The decks are the same families at measuring size. Each has 44-segment
sloped radials and a 12-segment mast. The head in (a) has 120 segments, the
counterpoise in (b) has 60, and the hat in (c4) is 4 x 12. Each solve runs
in a fresh process, interleaved and paired, for 3 rounds, and the table
gives medians. "cold" is the first solve and includes the BLAS pool's
start. "warm" is a second solve on the same solver, and its fill and factor
are taken from the fill report. RSS is the process peak.

| deck | N | segs | n | fill rows | dense cold / warm s | split cold / warm s | dense fill s | split fill s | dense factor s | split factor s | dense RSS MB | split RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a | 16 | 836 | 860 | 185 | 0.214 / 0.185 | 0.067 / 0.041 | 0.128 | 0.025 | 0.047 | 0.005 | 203 | 105 |
| a | 32 | 1540 | 1580 | 185 | 0.418 / 0.385 | 0.110 / 0.061 | 0.309 | 0.035 | 0.065 | 0.009 | 393 | 120 |
| b | 16 | 776 | 794 | 119 | 0.195 / 0.171 | 0.046 / 0.025 | 0.112 | 0.014 | 0.050 | 0.003 | 187 | 96 |
| b | 32 | 1480 | 1514 | 119 | 0.376 / 0.354 | 0.083 / 0.038 | 0.292 | 0.021 | 0.052 | 0.006 | 389 | 104 |
| c4 | 16 | 764 | 786 | 111 | 0.190 / 0.167 | 0.046 / 0.025 | 0.107 | 0.014 | 0.052 | 0.003 | 184 | 95 |
| c4 | 32 | 1468 | 1506 | 111 | 0.383 / 0.346 | 0.082 / 0.037 | 0.284 | 0.020 | 0.052 | 0.006 | 391 | 103 |

Where it does not pay:

- The cost is the fill of R/N + T rows, so the saving shrinks as T grows.
  When T is larger than R, the deck is refused rather than solved slowly.
- In free space these decks are cheap either way: the dense solve takes
  0.4 s and 390 MB. About 95 MB of each split row is the interpreter and
  numpy, not the solve.
- The dense factor of n = 1,580 is only 0.05 s on 8 threads. Here the
  saving is mostly in the fill. The factor saving that the issue's algebra
  promises shows up only at larger n.
- An earlier version was slower on its second solve (0.08 s against
  0.046 s). The N tiny harmonic factors ran on a threaded BLAS, which left
  its workers spinning into the next fill's OpenMP threads. The split now
  runs its factor and solve on one BLAS thread when T has 512 dofs or fewer
  (`_scope`).

### Byte identity (`probe_bytes.py`)

The probe was run on six decks that the harmonic route serves: a flat
screen, a sloped screen, a screen with reversed members, a C_N hat, a C_4
hat over 8 radials, and #1897's cage. It ran under bs2 and sinusoidal, for
compute_impedance and compute_port_solution, in three ways:

- on the base commit;
- on the branch with SUBSTRUCTURE "off";
- on the branch with SUBSTRUCTURE "fallback".

The output was identical in all three runs (md5 8795cda3...). The step-1
headed deck, run through MIRRORS = "fallback" on the base commit and on the
branch, was also identical (f1903f21...).

### Suites

The suites were run with `pytest -n 6` on Skylake, at base `902b1035` and on
the branch:

| lane | base | branch |
|---|---|---|
| default | 16,156 passed | 16,182 passed (+26: `tests/test_substructure_split_2238.py`) |
| `integration and not slow and not memgate` | 3,913 | 3,913 |
| `slow and not memgate and not crossgate and not nightly` | 913 | 913 |

`uvx ruff@0.16.5 check .` and `format --check .` are both clean.
