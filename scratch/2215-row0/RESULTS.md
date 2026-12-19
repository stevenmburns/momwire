# momwire#2215: the transmitted table's θ = 0 row, and the lattice that holds it

Base: momwire `b6de0771` (origin/main, 0.108.0). Measured on Rocketlake under
`flock -s ~/timing.lock`, on a heavily loaded box (load around 80), so wall
times are good to a factor of about 1.5. "Before" runs used `frozen/`, an
untracked copy of the base package placed on `PYTHONPATH`. Only the decks are
committed. Every deck is invented.

## The metric

G-U3-8's per-surface relative error against `t_surfaces_direct` at the scored
point, with two floors on the denominator:

- 1e-3 of that surface's maximum along the scored line;
- 1e-8 of its maximum over the whole scored set.

The second floor covers the θ = 90° row, where some surfaces vanish
identically. Without the line floor, a surface passing through a deep null
scores the null rather than the interpolant. Example: soil A's TrhoH at 28 MHz
sits at 2.4e-4 of its row's scale, where the error is 3.3e-7 of scale. The
lateral-wave misses run from 1e-2 to 1 of scale, so the floor hides none of
them. The near band R < 0.01 λ_p is reported separately, because G-U3-8 pins
it at 5e-3.

## Reproduction (shipped lattice: Δln R 0.1, Δθ 3°, 2 λ_p table)

`probe_row0.py` scores the θ = 0 row at its ln R mid-cells (`row0_main_2wl.jsonl`):

| cell | z′ | worst | surface | at R |
|---|---|---|---|---|
| C (5, 1 mS/m), 28.4 MHz | 0.3 m | **7.25e-2** | TphiH | 1.72 λ_p |
| A (13, 5 mS/m), 28.4 MHz | 0.3 m | 5.02e-2 | TphiH | 1.15 λ_p |
| C, 28.4 MHz | 0.05 m | 4.1e-2 | | |
| A, 28.4 MHz | 0.05 m | 3.1e-2 | | |
| A and C, 7 MHz | | 7.5e-4 and 7.4e-4 | | |

The defect is not confined to the issue's cell:

| ground and frequency | worst on the shipped lattice |
|---|---|
| dry sand (3, 0.1 mS/m), 7 MHz | 1.4e-2 |
| dry sand, 28 MHz, 8 λ_p table | 1.1 |
| soil B (20, 30 mS/m), 7 MHz, z′ 0.3 | 2.3e-3 |
| fresh water (80, 10 mS/m), 7 MHz | 0.08 to 0.25 |
| fresh water, 21–28 MHz | O(1) |

The θ axis misses too, at θ ≈ 0, even with the ln R step fixed:

| cell | worst θ mid-cell |
|---|---|
| C/28.4 | 1.27e-2 at 1.5° |
| A/28.4 | 7.2e-3 |
| dry sand, 14 MHz | 1.6e-2 |
| fresh water, 7 MHz | 2.1e-2 |

**Cause.** The lower medium's own lateral wave, e^{−jk_m ρ}, rides on the
interface rows. The table's divide-out does not flatten it.

- Relative to the divide-out, its phase runs (Re k_m − k_p)·ρ.
- It dies as e^{−|Im k_m| ρ}.
- Across θ it is evanescent over z = R·θ.

The error is the cubic interpolant's, h⁴. On C/28.4 it reads 7.3e-2, 5.8e-3,
1.2e-3 and 3.6e-4 at n = 1, 2, 3, 4.

## The rule

Each axis takes an integer subdivision of its shipped step. An integer keeps
every shipped node, so `r_min_bucket`'s whole-step coincidence still holds.

    F = max(Re k_m − k_p, 0)/k_p · min(k_p·r_max, ENV·k_p/|Im k_m|)
    n_R = ⌈1 + 0.40·max(F_R − 1.0, 0)⌉           ENV 2
    n_θ = ⌈(1 + 0.33·max(F_θ − 1.9, 0)^1.2) · s⌉   ENV 1, s = θ step / 3°

The rule depends only on (ε̃, k₂, r_max), which are already in the cache key. The
C++ twin (`_somm_transmitted_core.cpp`) computes the same integers, and the
executable store's magic is now `MWTRANSGRID3`. The Python disk cache
fingerprints module constants, so it invalidates itself.

**Fit.** The fit is the smallest bound with no cell under its measured requirement, where:

```
req = max(largest failing n, first passing n · (worst/1e-3)^{1/4})
```

The data:

- R axis (`refit.py`): `need_2wl_f3.jsonl` and `need_8wl.jsonl`. Two
  `need_8wl` records, (3, 0.1 mS/m) and (5, 1 mS/m) at 30 MHz, are skipped.
  They read 3.03 at θ = 90° from before the global floor existed; their
  28.4 MHz neighbours pass.
- θ axis (`refit_t.py`): `theta_2wl_f3.jsonl`, joined with the validation
  sweep's own estimates.

The bound is loose. The rule's total nodes run about 1.8x the per-cell
need on the R axis and about 1.4x on θ.

**Why n_R ≥ 2 on every ground.** The cells just outside the G-U3-8 near band
(R 0.01–0.02 λ_p, θ 24–30°) read 1.1e-3 to 1.8e-3 on the shipped step at
1.8–7 MHz. That miss depends on the lattice's phase, not on the reach, so the
knee sits under every ground's F. Soil A at 7 MHz gets n_R = 3, n_θ = 1.

## Validation at the rule's own lattice (`val.py`, `val.jsonl`, `val2.jsonl`)

The validation covers 81 in-domain cells:

- five grounds × 1.8–30 MHz × z′ 0.05 / 0.3 m on 2 λ_p tables;
- 12 cells on 8 λ_p tables.

Fresh water at 28.4 and 30 MHz with z′ 0.3 m is past the λ_m/4 ladder cap,
so it is out of domain and refused by name. The scoring covers:

- every ln R mid-cell on every θ ≤ 20° row and every second row above;
- every θ mid-cell on every shipped-step R node.

**Every cell is ≤ 1e-3.** The tightest cell is fresh water at 21 MHz, z′ 0.3:
R 8.2e-4 and θ 7.2e-4 at n = 14, m = 10. The θ gain was raised twice during
validation. At gain 0.30 and power 1.0 that cell read 4.8e-3, and fresh water
at 14 MHz read 1.1e-3. The largest near-band value is 3.1e-3, under the 5e-3
pin.

## Cost (`cost.py`, `cost.jsonl`; one rung; cold, in-process, fill seconds on a loaded box)

| cell | before n_r×n_th, bytes, fill | after subdiv, n_r×n_th, bytes, fill |
|---|---|---|
| A 7.15 MHz z′0.15, 2 λ | 82×31, 203 kB, 0.71 s | 3×1, 234×31, 580 kB, 1.82 s |
| A 7.1 MHz z′0.3, 0.5 λ | 68×31, 169 kB, 0.37 s | 3×1, 192×31, 476 kB, 0.89 s |
| B 7 MHz z′0.3, 2 λ | 82×31, 203 kB, 0.70 s | 2×1, 158×31, 392 kB, 1.02 s |
| A 7 MHz z′0.05, 8 λ | 95×61, 464 kB, 1.59 s | 3×1, 275×61, 1.34 MB, 3.99 s |
| A 28.4 MHz z′0.05, 2 λ | 82×31, 203 kB, 0.64 s | 6×3, 462×91, 3.36 MB, 7.32 s |
| C 28.4 MHz z′0.3, 2 λ | 82×31, 203 kB, 0.34 s | 7×5, 538×151, 6.50 MB, 9.33 s |
| dry sand 14 MHz z′0.05, 2 λ | 82×31, 203 kB, 0.82 s | 5×5, 386×151, 4.66 MB, 9.98 s |
| fresh water 7 MHz z′0.05, 2 λ | 82×31, 203 kB, 0.77 s | 6×3, 462×91, 3.36 MB, 9.07 s |

**Deck cold wall** (`z_run.py`, the NEC-5 drop-in's render, `MOMWIRE_SOMM_CACHE=0`).
The decks are invented: a quarter-wave vertical 0.1 m up, over 8 detached
radials 0.05 m deep, under GN 2.

- bs2 and razor2p read no transmitted grid on these decks
  (`route_count.py`; bs2's detached decks take the crossing serve). Their
  printouts are **byte-identical** before and after.
- sg reads the grid:

| deck | sg before | sg after |
|---|---|---|
| v7_rad8_A (7.1 MHz, soil A) | 1.71 s | 2.18 s |
| v14_rad8_C (14.1 MHz, soil C) | 1.45 s | 2.02 s |
| v28_rad8_A (28.4 MHz, soil A) | 1.32–1.40 s | 4.0–4.9 s |
| v28_rad8_C (28.4 MHz, soil C) | 1.44 s | 1.99–2.05 s |

## Answer moves (`zfull.py`, `zfull.jsonl`)

Full-precision Zin = 1/Y, compared with momwire's own 3x refinement of the
same table on both axes (FINE=3):

| deck | basis | \|after−before\|/\|Z\| | before vs ref | after vs ref |
|---|---|---|---|---|
| v7_rad8_A | sg | 1.03e-7 | 1.13e-7 | 1.06e-8 |
| v7_rad8_A | sinusoidal | 1.11e-7 | 1.22e-7 | 1.19e-8 |
| v14_rad8_C | sg | 4.38e-7 | 4.68e-7 | 2.93e-8 |
| v14_rad8_C | sinusoidal | 4.67e-7 | 4.97e-7 | 2.97e-8 |
| v28_rad8_A | sg | 1.13e-7 | 1.14e-7 | 5.67e-10 |
| v28_rad8_A | sinusoidal | 1.27e-7 | 1.28e-7 | 5.84e-10 |
| v28_rad8_C | sg | 4.90e-7 | 5.23e-7 | 3.22e-8 |
| v28_rad8_C | sinusoidal | 5.48e-7 | 5.82e-7 | 3.45e-8 |

Every move goes toward the reference, by 10x to 200x. In the five-figure
printout, only sg's last digit moves, on two decks: 44.909 → 44.910 and
39.618 → 39.619.
