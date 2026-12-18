# 2026-12-17: the NEC-4.2 slot on a two-radius crossing node (momwire#2411)

**Decision (Steve, 2026-12-17): a documented gap.** `nec42-bs2` keeps its
converged, NEC-5-like answer on a crossing node that joins two wire radii. It
does not chase licensed NEC-4.2 there. `tests/test_nec42_two_radius_crossing_2411.py`
pins this, so moving toward NEC-4.2 on that node has to be a deliberate change.
The user-facing account is in `site/src/content/docs/reference/eznec-nec5.md`,
"The NEC-4.2 slot where a buried rod meets a wire of another radius".

## What was asked

An invented buried Beverage (`b0_orig` below) has two 1.5 m rods of 6 mm and a
150 m wire 2 m up, of 1 mm, with 470 Ω at the far riser. On it the NEC-4.2 slot
read 599.2 − j56.6 Ω, where licensed NEC-4.2 read 574.1 − j34.1 Ω (5.9 %).
Licensed NEC-5 read 597.2 − j48.5 Ω. The question was which part of the
structure the two splits come from.

## Method

- Every deck is invented, at 3.5 MHz, over the issue deck's ground: GN 2,
  εr 13, σ 0.005 S/m, with GE −1. The free-space decks are the only exception.
- Licensed NEC-4.2 (`bench-nec42/exe/nec42`, sha256 02c6fc87…) and licensed
  NEC-5 (`nec5-ripplefix`, sha256 4f27b568…) ran on Haswell. They were run as
  black boxes, one fresh directory per run, under `OMP_NUM_THREADS=1`. The
  commands are in `tests/fixtures/nec42_two_radius_crossing_2411/README.txt`.
- Our slots ran in-process through `momwire.dropin.nec5._shell.render`, at
  origin/main 7a4c6769, on Rocketlake.
- % is |ΔZ| / |Z_ref|.
- **Caveat on the NEC-5 columns.** Licensed NEC-5 drives a knot, and the
  NEC-4.2 dialect drives a segment centre. On decks fed on a short riser
  segment, the licensed engines therefore feed at slightly different points.
  On `v5_r6p0_m24`, for example, `nec5-bs2` is 0.4 % from NEC-5 while
  `nec42-bs2` is 1.3 % from it. The comparison that decides the slot,
  `nec42-bs2` against NEC-4.2, shares one reading.

## Findings

1. **Smallest shape that splits: a two-radius crossing node.** It is a 1.5 m
   rod of 6 mm below the interface, joined to a 1 mm vertical
   (`v5_r6p0_m6`): `nec42-bs2` is 5.4 % from NEC-4.2, and NEC-5 is 4.9 % from
   NEC-4.2. With a 1 mm rod (`v4_uni`, `v5_r1p0`), `nec42-bs2` is 0.18–0.32 %
   from NEC-4.2.
2. **On that node, licensed NEC-4.2 does not settle with the rod's mesh.**
   - 6 mm rod in 6 / 24 segments: 130.7 − j585.3 Ω, then −39.8 − j489.4 Ω.
   - The 0.3 m-riser variant in 48 segments (`v2_rod_m48`): −1786 + j408 Ω.
   - Licensed NEC-5 and `nec42-bs2` each move by under 1 Ω across the same
     meshes.
   - At the coarse mesh, NEC-4.2 barely responds to the rod's radius. From
     1 mm to 6 mm its R moves 0.6 Ω, and NEC-5's moves 30 Ω (the `v5_*_m6`
     rows).
   - The same mesh dependence is in free space, at a 6:1 step fed next to the
     junction (`fs_step_*`). NEC-4.2's X goes −3205 → −3403 → −3542 Ω at 6,
     24 and 48 segments, while NEC-5 stays near −2940 Ω.
3. **A coarse riser moves NEC-4.2 by about 10 %, even with one radius.** On the
   1 mm-rod Beverage, a riser of one 1.7 m segment above the 0.3 m fed segment
   (`b8_rodr1`) reads 575.8 − j36.7 Ω. With that riser split into 7 segments
   (`b10_r1_riser7`) it reads 636.1 − j56.7 Ω. NEC-5 and `nec42-bs2` move by
   under 0.5 %.
   - On `b0_orig` the two effects partly cancel. For NEC-4.2, refining the
     riser moves R by +60 Ω and thinning the rods by +2 Ω. For `nec42-bs2`
     the same steps move it by 0 and +32 Ω.
4. **The buried-wire kernel and the uniform crossing node agree.**
   - Buried horizontal rods: `nec42-bs2` is 0.47 % from NEC-4.2 at 81
     segments, and the gap shrinks with the mesh.
   - Buried vertical dipoles: 0.83 % at 81 segments.
   - Uniform crossings: 0.2–0.3 %.
   - Uniform Beverages, meshed near 0.25 m: 0.6–0.8 %.
5. **The bases.**
   - Where `nec42-sinusoidal` serves today, it agrees with NEC-4.2 to
     0.01–0.5 %. That covers above ground, free space, buried rods, buried
     verticals and the uniform single crossing.
   - It refuses the two-radius node (momwire#1630) and decks with several
     crossing nodes (momwire#1223) by name.
   - As instrumentation only, with `_refuse_crossing_scope` overridden in a
     scratch script, it reproduces NEC-4.2 on those decks as well, divergence
     included:
     - `b0_orig`: 573.67 − j34.12 Ω
     - `v5_r6p0_m24`: −40.90 − j488.81 Ω
     - `v2_rod_m48`: −1786.35 + j408.57 Ω
   - So the split is the basis family's behaviour at the node, not the ground
     model. Lifting those refusals was not adopted.
6. **A wire ending on the interface with nothing buried below it**
   (`b1_norods`, `v0_nocross`, and the one-rod Beverages): both slots refuse
   it by name. The two licensed engines differ by 55 % there.

## Mesh guidance for antennaknobs

When a design is compared against NEC-4.2, mesh rods and risers so that
neighbouring segments at a junction near the ground have similar lengths. In
the measured case, about 0.25 m everywhere near the ground brought NEC-4.2
within 1.1–1.5 % of NEC-5 with one radius. Intermediate length ratios were not
measured. Where rod and wire radii differ, expect NEC-4.2 to depend on the mesh
and the nec42 slot not to.

## The bisection table

| deck | NEC-4.2 | NEC-5 | nec42-bs2 | nec42-sinusoidal | nec5-bs2 | N5 vs N42 % | bs2 vs N42 % | sin vs N42 % | bs2 vs N5 % |
|---|---|---|---|---|---|---|---|---|---|
| a_dip | 7.5-2351.4j | 7.0-2298.2j | 7.3-2324.2j | 7.5-2351.6j | 6.9-2270.5j |  2.26 |  1.16 |  0.01 |  1.13 |
| ag_step_m24 | 9.8-3387.1j | 9.0-2922.9j | 9.2-3074.9j | 9.8-3389.3j | 8.9-2888.3j | 13.70 |  9.22 |  0.07 |  5.20 |
| ag_step_m48 | 10.0-3525.2j | 9.0-2918.4j | 9.2-3073.5j | 10.0-3528.6j | 8.9-2887.0j | 17.21 | 12.81 |  0.10 |  5.31 |
| ag_step_m6 | 9.4-3189.6j | 9.0-2941.5j | 9.2-3079.1j | 9.4-3189.6j | 8.9-2892.0j |  7.78 |  3.47 |  0.00 |  4.68 |
| b0_orig | 574.1-34.1j | 597.2-48.5j | 599.2-56.6j | refused | 597.3-52.6j |  4.74 |  5.86 |   -   |  1.39 |
| b10_r1_riser7 | 636.1-56.7j | 628.1-50.9j | 630.8-56.5j | refused | 628.2-52.8j |  1.54 |  0.82 |   -   |  0.99 |
| b11_r6_riser7 | 634.2-53.9j | 597.6-51.1j | 599.2-57.1j | refused | 597.3-52.9j |  5.77 |  5.53 |   -   |  1.03 |
| b12_r1_uni | 634.3-56.0j | 629.0-51.8j | 630.8-56.5j | refused | 628.2-52.8j |  1.08 |  0.56 |   -   |  0.80 |
| b13_r6_uni | 632.5-53.3j | 598.1-52.0j | 599.2-57.1j | refused | 597.3-52.9j |  5.42 |  5.29 |   -   |  0.87 |
| b14_r1_m12 | 636.6-56.2j | 627.8-50.9j | 630.8-56.5j | refused | 628.2-52.7j |  1.62 |  0.92 |   -   |  1.01 |
| b15_r1_h160 | 634.7-56.2j | 628.8-51.4j | 630.8-56.5j | refused | 628.2-52.8j |  1.20 |  0.62 |   -   |  0.87 |
| b1_norods | 723.5-30796.3j | 369.5-13829.0j | refused | refused | refused | 55.09 |   -   |   -   |   -   |
| b2_feedrod | 416.4+234.6j | 414.5+255.2j | refused | refused | refused |  4.33 |   -   |   -   |   -   |
| b3_farrod | 963.7-31216.5j | 531.5-14100.0j | refused | refused | refused | 54.82 |   -   |   -   |   -   |
| b4_rod05 | 756.5-80.4j | 743.4-79.4j | 745.6-85.7j | refused | 740.3-83.6j |  1.72 |  1.59 |   -   |  0.88 |
| b5_rod30 | 517.5-9.8j | 549.8-30.3j | 551.2-37.8j | refused | 550.1-33.7j |  7.40 |  8.47 |   -   |  1.38 |
| b6_mesh2 | 556.6-30.1j | 597.2-48.9j | 599.1-56.6j | refused | 597.2-52.5j |  8.03 |  8.97 |   -   |  1.31 |
| b7_rodmesh | 558.1-30.7j | 596.8-48.5j | 599.1-56.6j | refused | 597.2-52.5j |  7.62 |  8.66 |   -   |  1.40 |
| b8_rodr1 | 575.8-36.7j | 627.6-48.2j | 630.8-55.9j | refused | 628.2-52.4j |  9.20 | 10.10 |   -   |  1.33 |
| b9_rod24 | 376.7-10.4j | 596.6-48.5j | 599.0-56.5j | refused | 597.1-52.5j | 59.20 | 60.23 |   -   |  1.40 |
| bs_step_m24 | 112.5-570.1j | 107.9-584.6j | 107.6-575.1j | refused | 107.3-581.4j |  2.63 |  1.21 |   -   |  1.61 |
| bs_step_m6 | 110.4-569.0j | 108.6-585.1j | 107.8-575.2j | refused | 107.5-581.5j |  2.79 |  1.16 |   -   |  1.67 |
| fs_step_m24 | 3.7-3403.2j | 3.4-2937.4j | 3.5-3089.9j | 3.7-3405.4j | 3.4-2902.5j | 13.69 |  9.21 |  0.07 |  5.19 |
| fs_step_m48 | 3.8-3541.6j | 3.4-2932.9j | 3.5-3088.5j | 3.8-3545.0j | 3.4-2901.2j | 17.19 | 12.79 |  0.10 |  5.31 |
| fs_step_m6 | 3.6-3205.0j | 3.4-2955.9j | 3.5-3094.1j | 3.5-3204.9j | 3.4-2906.2j |  7.77 |  3.46 |  0.00 |  4.67 |
| h_d002 | 124.7+38.0j | 122.3+32.6j | 123.7+36.0j | 123.3+34.3j | 120.4+30.1j |  4.55 |  1.73 |  3.03 |  2.91 |
| h_d01 | 112.9+42.1j | 110.6+36.6j | 112.1+40.5j | 113.1+42.8j | 109.1+33.6j |  4.97 |  1.52 |  0.56 |  3.58 |
| h_d05 | 102.3+44.7j | 100.6+39.1j | 101.9+42.9j | 102.7+45.2j | 99.8+36.5j |  5.25 |  1.71 |  0.52 |  3.68 |
| h_d05_L3 | 170.7-62.8j | 163.0-61.8j | 166.4-61.7j | 170.9-62.9j | 155.8-59.3j |  4.25 |  2.40 |  0.13 |  1.98 |
| h_d05_m41 | 101.2+41.3j | 100.2+38.2j | 101.1+40.3j | 101.5+41.7j | 99.5+36.2j |  3.00 |  0.92 |  0.52 |  2.15 |
| h_d05_m81 | 100.4+39.1j | 99.9+37.3j | 100.4+38.6j | 100.8+39.5j | 99.2+35.6j |  1.72 |  0.47 |  0.52 |  1.31 |
| h_d05_r1 | 128.5+64.0j | 127.2+57.3j | 128.3+61.8j | 128.9+64.5j | 127.0+55.4j |  4.77 |  1.52 |  0.45 |  3.35 |
| h_d15 | 96.4+47.1j | 95.0+41.3j | 96.0+44.8j | 96.5+47.0j | 94.5+38.8j |  5.62 |  2.16 |  0.09 |  3.59 |
| h_d50 | 93.9+50.3j | 92.7+44.5j | 93.5+48.1j | 93.9+50.3j | 92.5+42.0j |  5.60 |  2.13 |  0.04 |  3.59 |
| hv_cross | 83.5-500.8j | 67.3-524.2j | 66.6-516.1j | refused | 66.8-522.4j |  5.60 |  4.48 |   -   |  1.55 |
| hv_m10 | 83.6-500.8j | 67.5-524.1j | 66.6-516.1j | refused | 66.8-522.4j |  5.57 |  4.50 |   -   |  1.52 |
| hv_m40 | 82.8-500.2j | 67.1-524.7j | 66.6-516.1j | refused | 66.8-522.4j |  5.74 |  4.47 |   -   |  1.64 |
| v0_nocross | 279.5-32947.9j | 84.1-14536.0j | refused | refused | refused | 55.88 |   -   |   -   |   -   |
| v1_cross | 128.6-578.0j | 101.7-585.9j | 100.7-576.1j | refused | 100.5-582.4j |  4.73 |  4.72 |   -   |  1.66 |
| v2_rod_m12 | 113.6-569.3j | 101.3-585.7j | 100.6-576.0j | refused | 100.5-582.3j |  3.54 |  2.52 |   -   |  1.64 |
| v2_rod_m24 | -45.2-479.9j | 101.1-585.6j | 100.5-576.0j | refused | 100.4-582.3j | 37.44 | 36.21 |   -   |  1.63 |
| v2_rod_m3 | 129.1-578.7j | 102.3-586.2j | 100.8-576.1j | refused | 100.7-582.5j |  4.70 |  4.80 |   -   |  1.72 |
| v2_rod_m48 | -1785.9+408.4j | 100.9-585.6j | 100.5-575.9j | refused | 100.3-582.2j | 116.41 | 116.14 |   -   |  1.62 |
| v2_rodonly | 1043.5-527.1j | refused | 873.8-445.4j | 1060.9-535.7j | refused |   -   | 16.11 |  1.66 |   -   |
| v3_rodr1 | 129.9-579.6j | 131.7-597.6j | 131.2-587.7j | 129.9-579.7j | 130.6-594.1j |  3.04 |  1.38 |  0.02 |  1.61 |
| v3_rodr1_m12 | 130.5-579.8j | 131.4-597.4j | 131.2-587.7j | 130.4-579.8j | 130.5-594.1j |  2.97 |  1.33 |  0.01 |  1.59 |
| v3_rodr1_m24 | 130.7-579.8j | 131.2-597.4j | 131.1-587.7j | 130.8-579.9j | 130.5-594.1j |  2.96 |  1.33 |  0.02 |  1.59 |
| v4_uni_m12 | 132.2-587.0j | 131.1-593.2j | 130.8-585.6j | 132.0-586.9j | 130.3-591.0j |  1.06 |  0.31 |  0.04 |  1.25 |
| v4_uni_m24 | 132.3-586.9j | 130.9-593.1j | 130.8-585.6j | 132.4-587.0j | 130.3-591.0j |  1.07 |  0.32 |  0.03 |  1.24 |
| v4_uni_m6 | 131.3-586.7j | 131.4-593.4j | 130.9-585.7j | 131.4-586.8j | 130.4-591.1j |  1.11 |  0.18 |  0.02 |  1.27 |
| v5_r1p0_m24 | 132.3-586.9j | 130.9-593.1j | 130.8-585.6j | 132.4-587.0j | 130.3-591.0j |  1.07 |  0.32 |  0.03 |  1.24 |
| v5_r1p0_m6 | 131.3-586.7j | 131.4-593.4j | 130.9-585.7j | 131.4-586.8j | 130.4-591.1j |  1.11 |  0.18 |  0.02 |  1.27 |
| v5_r1p1_m24 | 131.7-586.5j | 129.3-592.5j | 129.2-585.0j | refused | 128.7-590.4j |  1.08 |  0.49 |   -   |  1.24 |
| v5_r1p1_m6 | 131.3-586.6j | 129.8-592.7j | 129.3-585.0j | refused | 128.8-590.4j |  1.05 |  0.43 |   -   |  1.27 |
| v5_r2p0_m24 | 122.5-581.0j | 119.3-588.6j | 119.0-581.1j | refused | 118.7-586.5j |  1.39 |  0.58 |   -   |  1.25 |
| v5_r2p0_m6 | 131.3-586.4j | 119.8-588.8j | 119.1-581.2j | refused | 118.8-586.5j |  1.95 |  2.21 |   -   |  1.28 |
| v5_r6p0_m24 | -39.8-489.4j | 100.7-581.5j | 100.2-574.0j | refused | 100.2-579.3j | 34.22 | 33.32 |   -   |  1.27 |
| v5_r6p0_m6 | 130.7-585.3j | 101.4-581.7j | 100.4-574.0j | refused | 100.3-579.4j |  4.93 |  5.40 |   -   |  1.31 |
| vb_d1 | 221.5-97.8j | 212.1-94.9j | 216.1-95.7j | 221.9-98.0j | 201.3-90.2j |  4.06 |  2.40 |  0.19 |  1.74 |
| vb_m21 | 212.7-94.3j | 206.6-92.3j | 209.4-93.1j | 213.0-94.5j | 197.7-88.6j |  2.77 |  1.51 |  0.16 |  1.30 |
| vb_m41 | 206.5-91.9j | 202.4-90.5j | 204.3-91.1j | 206.7-92.0j | 193.9-87.0j |  1.91 |  1.04 |  0.11 |  0.89 |
| vb_m81 | 201.4-89.9j | 198.7-89.0j | 199.7-89.3j | 201.6-90.0j | 188.2-84.8j |  1.31 |  0.83 |  0.07 |  0.48 |
| vb_top_m21 | 217.5-98.0j | 211.0-95.8j | 214.0-96.7j | 217.8-98.2j | 202.0-92.0j |  2.87 |  1.58 |  0.13 |  1.32 |
| vb_top_m41 | 211.0-95.4j | 206.7-93.9j | 208.7-94.5j | 211.2-95.5j | 198.0-90.2j |  2.00 |  1.09 |  0.09 |  0.92 |

Deck shapes:

| deck | shape |
|---|---|
| `a_dip` | a 10 m horizontal dipole 2 m up, centre fed |
| `ag_step_m24` | the same stepped-radius wire 3 m above the ground (bottom at z = 3 m) |
| `ag_step_m48` | the same stepped-radius wire 3 m above the ground (bottom at z = 3 m) |
| `ag_step_m6` | the same stepped-radius wire 3 m above the ground (bottom at z = 3 m) |
| `b0_orig` | the #2411 beverage (two 1.5 m rods, 150 m at 2 m, 470 ohm far end) |
| `b10_r1_riser7` | the beverage, rods 1 mm, the upper riser in 7 segments |
| `b11_r6_riser7` | the beverage, rods 6 mm, the upper riser in 7 segments |
| `b12_r1_uni` | the beverage, rods 1 mm, every segment near 0.25 m |
| `b13_r6_uni` | the beverage, rods 6 mm, every segment near 0.25 m |
| `b14_r1_m12` | the beverage, rods 1 mm meshed 12, riser 7 |
| `b15_r1_h160` | the beverage, rods 1 mm, riser 7, horizontal 160 |
| `b1_norods` | the beverage with no buried part (risers end on the interface) |
| `b2_feedrod` | the beverage, buried rod at the feed end only |
| `b3_farrod` | the beverage, buried rod at the far end only |
| `b4_rod05` | the beverage, both rods 0.5 m |
| `b5_rod30` | the beverage, both rods 3.0 m |
| `b6_mesh2` | the beverage, mesh doubled on rods and wire |
| `b7_rodmesh` | the beverage, rods meshed 12 |
| `b8_rodr1` | the beverage, rods 1 mm radius |
| `b9_rod24` | the beverage, rods meshed 24 |
| `bs_step_m24` | 6 mm rod -1.5 to -0.5 m meshed 24, a 1 mm wire from -0.5 m through the interface (junction at 0), 10 m vertical |
| `bs_step_m6` | 6 mm rod -1.5 to -0.5 m meshed 6, a 1 mm wire from -0.5 m through the interface (junction at 0), 10 m vertical |
| `fs_step_m24` | free space: a 6 mm 1.5 m wire meshed 24, joined to a 1 mm 0.3 m fed segment and a 1 mm 9.7 m wire |
| `fs_step_m48` | free space: a 6 mm 1.5 m wire meshed 48, joined to a 1 mm 0.3 m fed segment and a 1 mm 9.7 m wire |
| `fs_step_m6` | free space: a 6 mm 1.5 m wire meshed 6, joined to a 1 mm 0.3 m fed segment and a 1 mm 9.7 m wire |
| `h_d002` | one buried horizontal rod 10 m, depth 0.02 m, centre fed |
| `h_d01` | one buried horizontal rod 10 m, depth 0.1 m, centre fed |
| `h_d05` | one buried horizontal rod 10 m, depth 0.5 m, centre fed |
| `h_d05_L3` | one buried horizontal rod 3 m, depth 0.5 m, 11 segments |
| `h_d05_m41` | one buried horizontal rod 10 m, depth 0.5 m, 41 segments |
| `h_d05_m81` | one buried horizontal rod 10 m, depth 0.5 m, 81 segments |
| `h_d05_r1` | one buried horizontal rod 10 m, depth 0.5 m, 1 mm |
| `h_d15` | one buried horizontal rod 10 m, depth 1.5 m, centre fed |
| `h_d50` | one buried horizontal rod 10 m, depth 5.0 m, centre fed |
| `hv_cross` | a buried horizontal 10 m rod at 0.5 m, a vertical from its end up 10 m, fed above the interface |
| `hv_m10` | buried horizontal 10 m at 0.5 m meshed 10, vertical drop to the interface, 10 m vertical |
| `hv_m40` | buried horizontal 10 m at 0.5 m meshed 40, vertical drop to the interface, 10 m vertical |
| `v0_nocross` | a 10 m vertical ending on the interface (no rod), fed at its base |
| `v1_cross` | a 1.5 m buried rod joined at the interface to a 10 m vertical, fed at its base |
| `v2_rod_m12` | a 1.5 m buried vertical rod (6 mm) meshed 12, joined at the interface to a 1 mm 10 m vertical fed at its base |
| `v2_rod_m24` | a 1.5 m buried vertical rod (6 mm) meshed 24, joined at the interface to a 1 mm 10 m vertical fed at its base |
| `v2_rod_m3` | a 1.5 m buried vertical rod (6 mm) meshed 3, joined at the interface to a 1 mm 10 m vertical fed at its base |
| `v2_rod_m48` | rod meshed 48 joined at the interface to a 10 m vertical |
| `v2_rodonly` | a 1.5 m buried vertical rod alone, fed at its top segment |
| `v3_rodr1` | as v1_cross with the rod 1 mm |
| `v3_rodr1_m12` | 1 mm rod meshed 12 joined at the interface to a 10 m vertical |
| `v3_rodr1_m24` | 1 mm rod meshed 24 joined at the interface to a 10 m vertical |
| `v4_uni_m12` | one 1 mm vertical from -1.5 m to 10 m in three wires, buried part meshed 12, above-ground segments 0.25 m |
| `v4_uni_m24` | one 1 mm vertical from -1.5 m to 10 m in three wires, buried part meshed 24, above-ground segments 0.25 m |
| `v4_uni_m6` | one 1 mm vertical from -1.5 m to 10 m in three wires, buried part meshed 6, above-ground segments 0.25 m |
| `v5_r1p0_m24` | a 1.0 mm buried rod 1.5 m meshed 24, a 1 mm vertical from the interface to 10 m (0.25 m segments), fed at its base |
| `v5_r1p0_m6` | a 1.0 mm buried rod 1.5 m meshed 6, a 1 mm vertical from the interface to 10 m (0.25 m segments), fed at its base |
| `v5_r1p1_m24` | a 1.1 mm buried rod 1.5 m meshed 24, a 1 mm vertical from the interface to 10 m (0.25 m segments), fed at its base |
| `v5_r1p1_m6` | a 1.1 mm buried rod 1.5 m meshed 6, a 1 mm vertical from the interface to 10 m (0.25 m segments), fed at its base |
| `v5_r2p0_m24` | a 2.0 mm buried rod 1.5 m meshed 24, a 1 mm vertical from the interface to 10 m (0.25 m segments), fed at its base |
| `v5_r2p0_m6` | a 2.0 mm buried rod 1.5 m meshed 6, a 1 mm vertical from the interface to 10 m (0.25 m segments), fed at its base |
| `v5_r6p0_m24` | a 6.0 mm buried rod 1.5 m meshed 24, a 1 mm vertical from the interface to 10 m (0.25 m segments), fed at its base |
| `v5_r6p0_m6` | a 6.0 mm buried rod 1.5 m meshed 6, a 1 mm vertical from the interface to 10 m (0.25 m segments), fed at its base |
| `vb_d1` | a buried vertical dipole 2 m long centred at z = -2 m, fed at centre |
| `vb_m21` | a buried vertical dipole 2 m, z -3 to -1 m, 21 segments, centre fed |
| `vb_m41` | a buried vertical dipole 2 m, z -3 to -1 m, 41 segments, centre fed |
| `vb_m81` | a buried vertical dipole 2 m, z -3 to -1 m, 81 segments, centre fed |
| `vb_top_m21` | a buried vertical dipole 2 m, z -2.05 to -0.05 m, 21 segments, centre fed |
| `vb_top_m41` | a buried vertical dipole 2 m, z -2.05 to -0.05 m, 41 segments, centre fed |
