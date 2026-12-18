# momwire#2418: bs2's node gap at short segments in a dielectric, 2026-12-18

The case is the issue's invented one: a 0.5 m dipole along y, 1 m deep in
εr 13, σ 0.005 S/m ground, at 299.79 MHz (λ = 1 m), a = 0.5 mm, spelled as
two wires meeting at the feed and driven there by a node gap. n is segments
a half, so h = 0.25/n m. All decks are invented. Licensed NEC-5
(`nec5-ripplefix`) ran on Haswell as a black box, one deck per fresh
directory, `OMP_NUM_THREADS=1`; only its printed input impedance is used.
momwire is origin/main `e2b8da4d`, Haswell `~/sh-12`, avx2 build.

## Answers

1. **The trigger is h/a at the node gap. The medium only sets how much it
   shows.** The excess is a shunt susceptance at the feed,
   ΔB = ωεa·f(h/a), with f a function of h/a alone. It collapses across
   radii to 3 figures (T4). Its share of Z is |Z|·ωεa·f(h/a):

   | case | \|Z\|·ωεa | f at h/a 3.1 | relative shift |
   |---|---|---|---|
   | buried, εr 13 (the issue) | 3.0e-2 | 4.7 | 14 % |
   | free space, the same 0.5 m dipole | 8.0e-4 | ~3–4.7 | 0.3 % |
   | free space, 10 m dipole at 14 MHz | 3.5e-5 | 4.7 | 2e-4 |

   The dielectric raises ε by 13, and it also makes this dipole 1.8 λ long
   in the medium, so |Z| is three times larger. Together that is 37 times
   the free-space exposure. The buried Green's function plays no part. An
   unbounded lossless εr 13 medium reproduces the buried ladder to 0.3 %
   (T5, `hom` against `burl`). The `hom` rows are free space at λ/√13 with
   Z divided by √13, which is exact for a homogeneous medium.
2. **It sits in the two segments at the node gap, and the reduced kernel
   causes it.**
   - A graded mesh, coarse everywhere except 1–2 segments at the gap,
     carries 90–95 % of the uniform mesh's excess (T8).
   - The exact ring kernel removes it completely (T3, T4). The extended
     kernel only delays it by one octave of h/a.
   - An unfed node is harmless: the one wire with a node at L/4 equals the
     one wire to every printed digit from n = 10 on (T6). At n = 4 the two
     differ by 0.7 %.
   - The one-wire point gap shows no excess. Its C1 spline holds the feed
     charge at zero; its fault is #2407's, a different one.
   - bs1 shows the same excess one octave of h/a later, and razor2p two
     octaves later (T4).
3. **There is no converged answer for bs2 to be wrong against.** The 273.5
   reference does not converge. Carried two more halvings, licensed NEC-5
   reads 273.42−j12.0, then 269.27−j34.5, then 261.64−j55.3 (T1).
   - Every gap-fed engine here adds susceptance at the zero-width-gap rate,
     4 ln2·ωεa per halving. NEC-5 measures 1.02 times that rate, and bs2
     under the exact kernel 1.03–1.04 (T3).
   - In this medium one halving adds 0.30 mS, 8 % of G. So the gap's
     reactance drift reaches R. In free space the same step is 0.25 % of G.
   - 273.5 is where NEC-5's B crosses zero, so R is stationary there.
   - The quantity that does converge is G. NEC-5 reads 3.650–3.659 mS and
     bs2 3.647–3.657 mS for h/a ≥ 3 (T2). They agree to 0.3 %.

   So the brief's condition for a build ("a clear bs2 defect with a correct
   answer") does not hold. Nothing was built. The proposals below would
   move answers or add behaviour, which is Steve's call.

## What is bs2's own

Two things are bs2's own, and they should be kept apart:

- **The reduced kernel's excess at the node gap**, f(h/a) in T4. It is
  0.64 at h/a 12.5, 1.5 at 6.25, 4.7 at 3.1, 21 at 1.6 and 185 at 0.78.
  bs2 departs from NEC-5 because of this term. The departure starts at
  h/a ≈ 6 in this medium (T3: 2.1 times the gap rate at 80 → 160).
- **A constant offset between bs2's node gap and NEC-5's gap.** Under the
  exact kernel, bs2's B exceeds NEC-5's by 0.51–0.53 mS (≈ 4.8 ωεa), flat
  from n = 80 to 640. Two zero-width gaps whose susceptance grows at the
  same log rate differ by a constant: here it acts like a gap about 3.3
  times narrower. This is a matter of gap definition, not a defect, and it
  is why bs2 and NEC-5 disagree in X at every mesh, coarse ones included.

## Proposals (not built)

- **P1: let `exact_kernel="auto"` reach a buried wire's coaxial pairs.**
  - Today the exact kernel is refused for buried wires (complex k_m), so
    the deck seam's "auto" never engages on the issue's deck (T9).
  - K_exact − K_reduced lives within a few radii, and there k_m·a = 0.011.
    So the correction is static to O((ka)²) and could be taken at Re(k_m),
    or at k = 0, on the below/below direct coaxial pairs.
  - Estimated move, from removing the T4 excess from B: the issue's
    258.5−j62.2 at n = 160 becomes ≈ 270.7−j27.4, and 272.7−j19.5 at
    n = 80 becomes ≈ 273.9−j7.3.
  - It touches the exact-kernel C++ and the buried fill, and it moves
    buried answers on decks below the auto threshold.
- **P2: key the auto threshold on the error, not on h/a.**
  - The threshold is 3 radii today. At h/a 3.12, just above it, the
    lossless-medium deck is 15 % off: 295.1−j71.2 against the exact
    kernel's 309.7−j25.4 (T9).
  - The estimate |Z|·ωεa·f(h/a) is cheap to form before the solve, if a
    coarse |Z| or the medium's η stands in for |Z|.
- **P3: an advisory.** `GapMeshFloor`'s reduced-kernel floor (δ/a 0.85)
  was measured in free space. In a dielectric bs2 is 14 % off at h/a 3.1
  with no warning. An advisory keyed on the same estimate would be a new
  advisory.
- **For comparisons:** on buried gap-fed decks, compare G, or Z with the
  gap's B removed, not R. R on these decks carries the gap reactance.

## Corrections to the #2407 evidence (PR #2423, still open)

- Its NEC-5 split X column is a factor of 10 low. It prints 76.4+j7.2,
  240.4+j7.8, 269.7+j3.1 and 273.5+j1.0, where NEC-5 prints +j71.6, +j77.7,
  +j30.7 and +j10.0 (T1).
- "Converges to 273.5" should become "R is stationary near 273.5": see
  answer 3.

## Files

- `probe_ladder.py`: one row per solve (bs2 / bs1 / razor2p; media `fs`,
  `bur`, `burl`, `hom`; spellings `split`, `one`, `unfed`, `graded:D:M`; any
  solver keyword as `key=val`).
- `run_all.sh`: every row below, into `results.jsonl` (132 rows, about 1
  minute on Haswell).
- `gen_oracle_decks.py`: the NEC-5 decks. `oracle_nec5.tsv` holds what
  NEC-5 printed.
- `tables.py`: the tables below, from those two files.

## Tables

### T1 buried split ladder, Z (ohm)

| n/half | h/a | NEC-5 | bs2 | bs1 | razor2p |
|---|---|---|---|---|---|
| 5 | 100.00 | 76.39+71.64j | 265.93+44.24j | 153.85+102.67j | 144.17+109.61j |
| 10 | 50.00 | 182.44+104.95j | 269.45+34.61j | 239.23+73.35j | 217.71+95.92j |
| 20 | 25.00 | 240.39+77.67j | 272.47+21.16j | 262.83+46.39j | 249.07+70.87j |
| 40 | 12.50 | 261.07+51.82j | 274.15+4.37j | 270.46+28.12j | 263.09+49.23j |
| 80 | 6.25 | 269.70+30.70j | 272.72-19.52j | 273.69+9.86j | 270.57+28.36j |
| 160 | 3.12 | 273.45+10.03j | 258.52-62.15j | 273.22-15.59j | 274.01+2.60j |
| 320 | 1.56 | 273.42-12.02j | 166.47-131.52j | 256.60-65.60j | 266.64-43.45j |
| 640 | 0.78 | 269.27-34.45j | — | — | — |
| 1280 | 0.39 | 261.64-55.32j | — | — | — |

### T2 the same as admittance: G and B (mS)

| n/half | h/a | NEC-5 G / B | bs2 G / B | bs1 G / B | razor2p G / B |
|---|---|---|---|---|---|
| 5 | 100.00 | 6.9645 / -6.5322 | 3.6591 / -0.6088 | 4.4972 / -3.0010 | 4.3955 / -3.3417 |
| 10 | 50.00 | 4.1184 / -2.3691 | 3.6510 / -0.4690 | 3.8209 / -1.1715 | 3.8466 / -1.6948 |
| 20 | 25.00 | 3.7667 / -1.2170 | 3.6482 / -0.2833 | 3.6898 / -0.6513 | 3.7141 / -1.0568 |
| 40 | 12.50 | 3.6852 / -0.7315 | 3.6467 / -0.0581 | 3.6578 / -0.3802 | 3.6723 / -0.6871 |
| 80 | 6.25 | 3.6604 / -0.4166 | 3.6481 / +0.2611 | 3.6490 / -0.1315 | 3.6557 / -0.3832 |
| 160 | 3.12 | 3.6521 / -0.1340 | 3.6568 / +0.8792 | 3.6482 / +0.2082 | 3.6492 / -0.0347 |
| 320 | 1.56 | 3.6503 / +0.1605 | 3.6986 / +2.9220 | 3.6580 / +0.9352 | 3.6533 / +0.5954 |
| 640 | 0.78 | 3.6540 / +0.4674 | — | — | — |
| 1280 | 0.39 | 3.6585 / +0.7735 | — | — | — |

### T3 B added per halving of the mesh, in units of 4 ln2 w eps a

| series | 5→10 | 10→20 | 20→40 | 40→80 | 80→160 | 160→320 | 320→640 | 640→1280 |
|---|---|---|---|---|---|---|---|---|
| NEC-5 buried | 13.85 | 3.83 | 1.62 | 1.05 | 0.94 | 0.98 | 1.02 | 1.02 |
| NEC-5 hom | 15.25 | 3.98 | 1.65 | 1.06 | 0.95 | 0.98 | 1.02 | 1.02 |
| bs2 buried | 0.47 | 0.62 | 0.75 | 1.06 | 2.06 | 6.80 | — | — |
| bs2 hom, exact kernel | 0.45 | 0.57 | 0.64 | 0.75 | 0.91 | 1.03 | 1.04 | — |
| bs2 hom, extended kernel | 0.45 | 0.58 | 0.65 | 0.79 | 1.10 | 2.02 | 8.20 | — |
| bs1 buried | 6.09 | 1.73 | 0.90 | 0.83 | 1.13 | 2.42 | — | — |
| razor2p buried | 5.48 | 2.12 | 1.23 | 1.01 | 1.16 | 2.10 | — | — |
| bs2 one wire, buried | — | 2.96 | 1.90 | 1.36 | 1.16 | 1.35 | — | — |

### T4 the reduced kernel's excess susceptance, (B_reduced − B_exact) / (w eps a)

| basis | medium | a mm | n/half | h/a | excess |
|---|---|---|---|---|---|
| bs2 | hom | 0.25 | 40 | 25.00 | 0.32 |
| bs2 | hom | 0.25 | 160 | 6.25 | 1.51 |
| bs2 | hom | 0.5 | 5 | 100.00 | 0.13 |
| bs2 | hom | 0.5 | 10 | 50.00 | 0.19 |
| bs2 | hom | 0.5 | 20 | 25.00 | 0.33 |
| bs2 | hom | 0.5 | 40 | 12.50 | 0.64 |
| bs2 | hom | 0.5 | 80 | 6.25 | 1.51 |
| bs2 | hom | 0.5 | 160 | 3.12 | 4.70 |
| bs2 | hom | 0.5 | 320 | 1.56 | 20.69 |
| bs2 | hom | 0.5 | 640 | 0.78 | 184.83 |
| bs2 | hom | 1 | 40 | 6.25 | 1.52 |
| bs2 | hom | 1 | 160 | 1.56 | 20.70 |
| bs2 | hom | 2 | 40 | 3.12 | 4.72 |
| bs2 | hom | 2 | 160 | 0.78 | 184.86 |
| bs2 | fs | 0.5 | 5 | 100.00 | -0.34 |
| bs2 | fs | 0.5 | 10 | 50.00 | -0.35 |
| bs2 | fs | 0.5 | 20 | 25.00 | -0.34 |
| bs2 | fs | 0.5 | 40 | 12.50 | -0.25 |
| bs2 | fs | 0.5 | 80 | 6.25 | 0.28 |
| bs2 | fs | 0.5 | 160 | 3.12 | 2.89 |
| bs2 | fs | 0.5 | 320 | 1.56 | 18.01 |
| bs1 | hom | 0.5 | 40 | 12.50 | 0.28 |
| bs1 | hom | 0.5 | 80 | 6.25 | 0.58 |
| bs1 | hom | 0.5 | 160 | 3.12 | 1.53 |
| bs1 | hom | 0.5 | 320 | 1.56 | 5.69 |
| bs1 | hom | 0.5 | 640 | 0.78 | 34.90 |
| razor2p | hom | 0.5 | 40 | 12.50 | 0.06 |
| razor2p | hom | 0.5 | 80 | 6.25 | 0.23 |
| razor2p | hom | 0.5 | 160 | 3.12 | 0.90 |
| razor2p | hom | 0.5 | 320 | 1.56 | 4.02 |
| razor2p | hom | 0.5 | 640 | 0.78 | 25.49 |

### T5 media, bs2 split vs NEC-5 split (Z, ohm; hom rescaled by 1/sqrt 13)

| n/half | h/a | fs NEC-5 | fs bs2 | bur NEC-5 | bur bs2 | burl NEC-5 | burl bs2 | hom NEC-5 | hom bs2 |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 100.00 | 77.64+27.35j | 83.21+45.10j | 76.39+71.64j | 265.93+44.24j | 69.75+77.56j | 295.32+66.28j | 69.79+77.53j | 294.77+65.67j |
| 10 | 50.00 | 80.86+37.99j | 83.51+45.79j | 182.44+104.95j | 269.45+34.61j | 183.89+127.06j | 301.10+54.55j | 183.91+126.72j | 300.49+53.97j |
| 20 | 25.00 | 82.28+42.28j | 83.79+46.34j | 240.39+77.67j | 272.47+21.16j | 257.79+103.94j | 306.87+37.85j | 257.53+103.50j | 306.19+37.34j |
| 40 | 12.50 | 83.04+44.42j | 84.06+46.77j | 261.07+51.82j | 274.15+4.37j | 287.82+75.10j | 311.23+16.49j | 287.39+74.70j | 310.46+16.08j |
| 80 | 6.25 | 83.54+45.66j | 84.36+47.10j | 269.70+30.70j | 272.72-19.52j | 301.98+49.64j | 311.92-14.64j | 301.45+49.30j | 311.08-14.90j |
| 160 | 3.12 | 83.92+46.41j | 84.85+47.27j | 273.45+10.03j | 258.52-62.15j | 309.60+23.67j | 295.93-71.24j | 309.00+23.43j | 295.10-71.17j |
| 320 | 1.56 | 84.22+46.81j | 86.23+46.87j | 273.42-12.02j | 166.47-131.52j | 312.05-4.86j | 176.38-155.54j | 311.41-4.98j | 176.14-155.10j |

### T6 spellings, buried, bs2 (Z, ohm)

| n/half (split at 4: n=5) | split, node gap | one wire, point gap | one wire + unfed node at L/4 |
|---|---|---|---|
| 4 | 265.93+44.24j | 92.34+135.10j | 92.97+135.57j |
| 10 | 269.45+34.61j | 180.27+132.74j | 180.27+132.74j |
| 20 | 272.47+21.16j | 223.69+108.91j | 223.69+108.91j |
| 40 | 274.15+4.37j | 249.28+81.92j | 249.28+81.92j |
| 80 | 272.72-19.52j | 263.71+56.77j | 263.71+56.77j |
| 160 | 258.52-62.15j | 271.89+32.36j | 271.89+32.36j |
| 320 | 166.47-131.52j | 275.42+2.05j | 275.42+2.05j |

### T7 radius at a fixed mesh, buried split (Z, ohm)

| a mm | n/half | h/a | NEC-5 | bs2 |
|---|---|---|---|---|
| 0.25 | 40 | 25.00 | 286.60+118.07j | 313.98+88.34j |
| 0.25 | 160 | 6.25 | 310.09+93.56j | 327.07+61.83j |
| 0.5 | 40 | 12.50 | 261.07+51.82j | 274.15+4.37j |
| 0.5 | 160 | 3.12 | 273.45+10.03j | 258.52-62.15j |
| 1 | 40 | 6.25 | 213.11-14.69j | 189.96-70.50j |
| 1 | 160 | 1.56 | 195.04-63.64j | 65.70-97.92j |
| 2 | 40 | 3.12 | 138.05-59.48j | 73.57-81.69j |
| 2 | 160 | 0.78 | 96.50-80.91j | 1.03-11.35j |

### T8 where the excess lives: graded meshes, hom, 38 coarse segments a half (h/a 13)

| fine span mm | segments in it | fine h/a | bs2 reduced | bs2 exact | excess / (w eps a) |
|---|---|---|---|---|---|
| 25 | 16 | 3.12 | 295.47-68.47j | 309.31-23.38j | 4.62 |
| 12.5 | 8 | 3.12 | 295.48-68.35j | 309.29-23.28j | 4.62 |
| 3.125 | 2 | 3.12 | 296.83-65.45j | 309.40-22.37j | 4.39 |
| 12.5 | 4 | 6.25 | 310.72-13.37j | 311.02+2.19j | 1.48 |
| 3.125 | 1 | 6.25 | 310.91-10.54j | 310.97+3.65j | 1.35 |

### T9 exact_kernel='auto' (what the deck seam binds for bs2)

| medium | n/half | h/a | default | auto | engaged |
|---|---|---|---|---|---|
| bur | 160 | 3.12 | 258.52-62.15j | 258.52-62.15j | no |
| bur | 320 | 1.56 | 166.47-131.52j | 166.47-131.52j | no |
| hom | 160 | 3.12 | 295.10-71.17j | 295.10-71.17j | no |
| hom | 320 | 1.56 | 176.14-155.10j | 302.26-54.03j | yes |

