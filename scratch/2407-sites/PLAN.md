# momwire#2407: feed_break at loads, TL ends and NT ports, then promotion

Steve, 2026-12-19: "yes, promote, and also extend it to loads, TLs, and
network ends." Branch `feat/2407-feed-break-sites-promote` (Rocketlake,
`~/sh-23`). Invented decks only.

## What the code already does (read before measuring)

On every centre-addressed path a lumped load, a TL end and an NT end are
already POINT PORTS of `BSplineSolver`, i.e. members of its `feeds` list:

- `deck._solver._sites` puts every feed, every LD 0/1/4 load and every
  network endpoint into one union port set, and `build_solver` hands each
  site to the solver as a feed (a load-only or network-only site at 0 V);
  only `_NATIVE_LOADING` (razor) keeps loads in the fill.
- `_feed_refine_sites` / `_feed_break_sites` (Python) and
  `feed_refine_sites` / `feed_break_sites` (C++ front) iterate the whole
  `feeds` list, not only the driven ones.

So the break ALREADY acts at every load, TL end and NT end with the flag on,
on both routes; `test_feed_break_cxx_2407`'s GROWTH table already counts the
loaded dipole's LD 0 as a second halved centre. Part A is therefore a
measurement question: does the break at each kind of NON-driven site help
(keep it, test it, document it), or not (then it must be excluded)?

## Method

`BSplineSolver` directly, free space, wires 1 mm radius, ladders x1, x3,
x9, x27, x81 (odd multipliers keep every site on a segment centre: segment
k of N maps to segment m(k-1)+(m+1)/2 of mN). The multi-port short-circuit
Y comes from one solve; the load / TL / NT is applied in port algebra, as
the NEC-4.2 slot does.

Three spellings per rung:

- `off`: feed_break=False (C1 everywhere);
- `feed`: the break at the driven feed only (a subclass that hides the
  non-driven ports from the two site functions);
- `all`: feed_break=True (the break at every port: today's code).

`feed` vs `all` isolates the site in question; `off` vs `all` is the whole
feature. The converged limit is the Richardson extrapolation of the two
finest rungs with the order measured from the three finest, taken per
spelling; the three limits must agree (that agreement is the check that the
limit is real). Errors are |Z(m) - Zlim| / |Zlim|.

Reference spelling (hand cut): one deck per kind re-spelled with the wire
split at the site into two wires and the site a node-gap port; with the feed
broken, it must equal `all` to ~1e-9.

## Decks

1. R: 10 m dipole, 14.2 MHz, 11 segments, centre fed, 50 ohm series at
   segment 3.
2. L: 6 m dipole, 14.2 MHz, 11 segments, centre fed, 2 uH series at
   segment 4.
3. trap: 10 m dipole, 14.2 MHz, 11 segments, centre fed, a parallel LC trap
   (1 uH, resonant at 21.2 MHz, 20 kohm parallel R) at segment 3.
4. TL end: two parallel 10 m dipoles 3 m apart, A centre fed, B driven only
   through a 50 ohm, 4 m lossless TL from A's centre to B's centre.
5. NT port: the same pair with an NT (reciprocal reactive 2-port) instead.
6. Range load (classification check): a 10 m dipole with LD 0 R on EVERY
   segment, scaled so the total stays fixed as the mesh refines; its limit
   is LD 2's distributed R' (`distributed_rlc`).

## LD classification (as the deck reader already routes them)

- LD 0, LD 1 (series / parallel RLC), LD 4 (fixed R+jX) on a segment: a
  lumped point load, a port at the segment centre -> broken.
- LD 2, LD 3 (per-metre RLC), LD 5 (conductivity), IS / insulation,
  `distributed_rlc`, `wire_conductivity`: wire materials in the fill, never
  ports -> never broken.
- LD 0/1/4 over a RANGE of segments: NEC defines it as one lumped load per
  segment, and the reader expands it into per-segment ports. Deck 6 decides
  whether breaking every one of them helps or hurts.

## Guard (Part B)

Where the break stops helping, in segment length over radius (h/a), free
space and buried: a centre-fed dipole at fixed length and frequency, the
radius swept so h/a at x1 runs ~1 to ~100, ladder to the limit, off vs on
error at x1. Threshold from where on's x1 error stops beating off's.

## Results (Rocketlake, avx2, 2026-12-19)

Scripts: `sites_ladder.py` (ladders, writes `sites_*.json` and the 2x2 Y
per rung to `sitesY_*.pkl`), `analyse_y.py` (gap-invariant entries),
`analyse_z.py` / `analyse_z2.py` (Zin against fine rungs), `handcut.py`,
`highz_ladder.py` (the coordinator's cases), `guard_ladder.py` with
`guard_an.py` / `guard_an2.py` (the guard). Logs `sites_*.log`.

### 1. What the break changes: one number per port

In the 2-port short-circuit Y of every deck, Re Y00, Re Y11 and the
transfer Y01 are the same for off, break-at-the-feed and break-everywhere:
1e-4 apart at x1, 1e-8 apart in the limit. Only Im Y_ii moves: the port's
own gap susceptance, i.e. the gap charge the C1 spline suppresses. Buried
(300 MHz and 7.15 MHz, er 13, sigma 0.005) the same holds for G - tan d B,
the gap-invariant admittance there (off = on to 1e-8 at fine rungs).

So the break matters where the site impedance is high (a small susceptance
change is a large Zin change there) and hardly at all where it is low. And
Zin has no true limit in any spelling: a delta gap's susceptance drifts as
the mesh refines (Z "limits" below come out at order 0.2-0.5, which is that
drift, not convergence). The reference used is therefore a FINE RUNG, and
the conservative one is the uncut spelling's own (it favours uncut).

### 2. Per site kind, |Zin(x1) - Zref| / |Zref|

`feed` = broken at the source only; `all` = broken at every port (the code
as it is). The site's own contribution is `feed` -> `all`. Reference: the
uncut spelling at x27 (11*27 segments per wire; x81 gives the same picture).

| deck | site Z | off | feed | all | site alone, x1 (feed vs all) |
|---|---|---|---|---|---|
| R: 50 ohm series, seg 3/11, 10 m dipole 14.2 MHz | low | 4.9e-3 | 8.6e-3 | 9.5e-3 | 8.6e-4 |
| L: 2 uH series, seg 4/11, 6 m dipole | moderate | 3.3e-2 | 2.7e-3 | 1.0e-3 | 1.7e-3 |
| trap: 1 uH par. LC at 21.2 MHz, 20 kohm, seg 3/11 | high | 2.4e-2 | 2.5e-2 | **1.2e-2** | 1.4e-2 |
| TL end, 50 ohm 4 m line, B dipole centre (~70 ohm) | low | 5.6e-2 | 5.2e-2 | 5.3e-2 | 1.5e-3 |
| NT port, B dipole centre (~70 ohm) | low | 1.7e-2 | 1.4e-2 | 1.5e-2 | 9.7e-4 |
| TL end, 450 ohm 3 m line, full-wave centre 28 MHz (~3 kohm) | high | 2.2e-1 | 2.2e-1 | **1.3e-2** | 2.2e-1 |
| NT port, full-wave centre 28 MHz (~3 kohm) | high | 1.2e-1 | 1.1e-1 | **1.7e-2** | 1.3e-1 |

Convergence: the site-alone difference (uncut site against cut) halves per
tripling (order ~0.7) in every deck: trap 1.4e-2, 6.3e-3, 3.1e-3, 1.8e-3,
1.5e-3; TL end at 3 kohm 2.2e-1, 9.1e-2, 4.3e-2, 2.4e-2, 2.0e-2. The cut
spelling's own x1 -> x3 step is small (trap 7e-3, TL hz 1e-3); the uncut's
is the error it is shedding.

Reading: at a HIGH-impedance site (trap, TL or NT end at a current
minimum) the uncut site is 2e-2 to 2e-1 off at x1 and the cut one 1e-2 to
2e-2; at a LOW-impedance site (R 50 ohm, TL / NT end on a ~70 ohm point)
the site's cut moves Zin 1e-3 or less, which is below what the ladder
resolves (the off-vs-all gap at the reference rung is 4e-4 to 1e-3 and
the shared drift 1e-2 to 6e-2), so neither benefit nor harm is measurable
there. The impedance, not the card type, decides; the solver cannot tell a
trap from a resistor without the frequency, nor a load from a source in a
Y-matrix readout. All three kinds keep the break.

The coordinator's high-impedance feeds (10.4 m dipole, a = 1 mm, free
space, Rocketlake re-run equal to the Haswell numbers):

| case | n | uncut | cut | G uncut | G cut |
|---|---|---|---|---|---|
| 28 MHz, centre | 10 | 3075.8+j1958.5 | 3165.3-j1912.3 | 2.31331e-4 | 2.31449e-4 |
| | 30 | 4250.4-j546.8 | 3085.3-j1952.4 | 2.31439e-4 | 2.31441e-4 |
| | 90 | 3645.7-j1569.8 | 3020.4-j1982.5 | 2.31395e-4 | 2.31395e-4 |
| | 270 | 3284.8-j1846.0 | 2967.7-j2004.9 | 2.31363e-4 | 2.31363e-4 |
| 14 MHz, 10 % from an end | 10 | 597.60-j153.21 | 578.76-j196.33 | 1.57016e-3 | 1.54952e-3 |
| | 30 | 591.12-j176.01 | 578.83-j194.02 | 1.55394e-3 | 1.55312e-3 |
| | 90 | 585.03-j184.93 | 579.29-j192.85 | 1.55403e-3 | 1.55402e-3 |
| | 270 | 582.37-j188.38 | 579.47-j192.34 | 1.55447e-3 | 1.55447e-3 |

G does not tell the spellings apart (equal to 6 figures from 90 segments;
at 10 the cut G is slightly further from the fine G at 28 MHz); the whole
difference is B. Against the uncut x270, the cut answer at 10 / 30
segments is 3.6e-2 / 6.0e-2 off (28 MHz) and 1.4e-2 / 1.1e-2 (14 MHz); the
uncut 1.0 / 4.3e-1 and 6.3e-2 / 2.5e-2.

### 3. Reference spelling

The R deck cut by hand at its load (two wires meeting there, the load a
node-gap port, the source still broken) against the one wire with
`feed_break`: 7.7e-14, 2.1e-13, 7.6e-13 at x1, x3, x9.

### 4. Runs and distributed loads: the LD classification

- LD 0, LD 1 (series / parallel RLC), LD 4 (fixed R+jX) on ONE segment: a
  lumped point load, a port at the segment centre: broken.
- LD 0/1/4 over a RANGE: the reader expands it into one point load per
  segment (NEC's own reading). Measured on a 10 m dipole with LD 0 on every
  segment (total R fixed at 100 ohm as the mesh refines) against LD 2's
  distributed R' (the same total): corrected for the feed segment's own
  share, uncut range = uncut LD 2 to 1e-5 at every rung; breaking every
  port moves Zin by < 1e-2 with no consistent sign against either fine
  reference (x1 better, x3 worse), and doubles the unknowns (x81: 4.9 s
  against 1.1 s). Breaking only the feed inside the run is slightly worse
  at x1 (0.79 against 0.51 ohm from the LD 2 fine answer). NO benefit: a
  run (ports within one segment of each other on a wire, feed included) is
  left smooth. The same rule leaves a feed spread over adjacent sub-feeds
  smooth, as the smoothed feed model already is.
- LD 2, LD 3 (per-metre RLC), LD 5 (conductivity), IS / insulation,
  `distributed_rlc`, `wire_conductivity`: materials in the fill, never
  ports: never broken.

### 5. Guard: segment length over radius

Free space, 0.5 m dipole at 300 MHz, radius 0.25 / 0.5 / 1 / 2 mm, odd
ladders 11..891; buried 1 m deep in er 13, sigma 0.005 at 300 MHz (same
radii) and 7.15 MHz (10 m, a = 1 mm). The break behaves while B_on - B_off
(the uncut spelling converging onto the cut one) SHRINKS with refinement;
where the cut spelling's own fault starts, it turns and grows. h_s is the
solved segment beside the break (half the caller's at a centre port):

| case | h_s/a where it still shrinks | flat | grows |
|---|---|---|---|
| free, a = 0.25 mm | 10.1 | | 3.37 (4.3e-5 -> 4.8e-5), 1.12 (1.7e-4) |
| free, a = 0.5 mm | 5.05 | | 1.68 (8.4e-5 -> 1.7e-4) |
| free, a = 1 mm | 7.58 | | 2.53 (1.7e-4 -> 2.3e-4) |
| free, a = 2 mm | 11.4 | 3.79 (3.55e-4 -> 3.63e-4) | 1.26 (1.1e-3) |
| buried, a = 0.25 mm | 10.1 | | 3.37 (5.6e-4 -> 6.2e-4) |
| buried, a = 0.5 mm | 5.05 | | 1.68 (1.1e-3 -> 2.3e-3) |
| buried, a = 1 mm | 7.58 | | 2.53 (2.2e-3 -> 3.0e-3) |
| buried, a = 2 mm | 11.4 | 3.79 (4.65e-3 -> 4.72e-3) | 1.26 (1.4e-2) |
| buried 7.15 MHz, a = 1 mm | 5.61 (still shrinking) | | |

The turn sits between h_s/a = 3.79 (no longer helping) and 5.05 (helping),
the same in free space and buried: the buried case is not a different
fault, its short wavelength just puts ordinary meshes there. Threshold:
h_s >= 4 a, i.e. a centre port needs its caller segment >= 8 a, a knot port
both neighbours >= 4 a. Below it the port is solved without the break
(`FeedBreakDeclined`).

### 6. Promotion: what default-on WOULD move (Part B, measured, not landed)

Measured with the promotion applied (reach 9, default on). It was then
withdrawn: see section 7. The committed tree keeps the feature opt-in, so no
golden moves in it.

Golden checks after `default=True`, Rocketlake avx2:

- `golden_printouts.py --check` (the NEC-5-dialect corpus, bs2 and razor2p):
  **0 of 108 moved.** A NEC-5-dialect deck addresses its ports at node gaps,
  where bs2's basis is already broken, so the break never acts there. Section
  4's node-gap test holds the same fact.
- `--corpus stable --check`: **31 of 92 moved, every one a `nec4 bs2` row.**
  Those are the NEC-4.2-dialect decks with a centre-addressed source, load or
  TL end. No sinusoidal, razor2p or NEC-5-dialect row moved.

The per-deck move is in `golden_moves.tsv` (`moves.py`): the first source's
Zin with the break on and off, and the worst |dZ|/|Z| over every source.

| family | decks | worst \|dZ\|/\|Z\| |
|---|---|---|
| 10 m half-wave dipole (ex0, ex6, gn1/2/3, gd, ld5, elevation, 3d, near field, xq, ne1) | 15 | 1.5e-2 |
| dipole with LD 4 load | 1 | 1.9e-2 |
| high-Z short dipole (13.9 MHz, -j8868) | 1 | 6.2e-2 |
| RLC-loaded dipole (p3) | 1 | 5.8e-2 |
| TL- and NT-fed arrays (cardioid, foursquare, m1, m2, p6) | 5 | 1.3e-3 to 2.4e-2 |
| junction, three frequencies, gn2 7 MHz, rp ranges (p1, p2, p7, p16, p29, p31) | 6 | 5.3e-3 to 2.2e-2 |
| buried dipole, GN 3 (0239) | 1 | 5.7e-1 |
| above-and-buried (p9) | 1 | 1.8e-1 |
| rf8 crossing (stable_path_b1_2298) | 1 | 6.4e-3 |

The moved printouts and only their manifest hashes were rewritten. The
manifest's `commit` and `regime` were left alone (the golden precedent). They
were rendered on Rocketlake, while the manifest's regime is Haswell. The check
reproduces bit-for-bit on Rocketlake: 0 of 92 moved after the rewrite.

**Do the moves go toward the converged limit?** `corpus_ladder.py` refines
each sample deck at x1/x3/x9(/x27): every GW count times m, and every address
moved to the same physical centre. Output: `corpus_ladder.log`. The error is
at x1, against the finest rung:

| deck | ref | off | on | toward? |
|---|---|---|---|---|
| p3 RLC loads | x27 | 7.4e-2 | 1.3e-2 | yes, 5.6x |
| 0233 short dipole, -j8265 | x27 | 7.3e-2 | 6.1e-3 | yes, 12x |
| 0225 dipole + LD 4 (about 108 ohm) | x27 | 1.9e-2 | 2.0e-2 | no: equal |
| 0239 buried GN 3 | x9 on | 6.2e-1 | 1.8e-1 | yes |
| 0239 buried GN 3 | x9 off | 4.2e-1 | 6.8e-2 | yes |
| p9 above + buried | x9 on | 2.3e-1 | 1.6e-2 | yes |
| p9 above + buried | x9 off | 1.8e-1 | 2.5e-2 | yes |

On the 0.5 m decks (0225, p3, 0233) the x27 rung's on and off are identical:
the guard declines there, because 297 segments of 1.68 mm put h_s = 0.84 mm
against a = 0.5 mm, which is 1.7a. That rung is therefore "a fine mesh with no
break", not a reference that favours either spelling.

Against it, the high-Z rows (0233 and p3) win by 12x and 5.6x. The buried rows
(0239 and p9) win against either spelling's fine rung. The low-Z row (0225,
about 108 ohm) is a draw at x1. That repeats section 2's low-Z result: the
delta gap's logarithmic susceptance drift is as large as the break's effect,
and no finite reference can say which spelling is nearer. At x9, off is nearer
the x27 rung (4.1e-3 against 7.8e-3). That rung is unbroken, so this is
expected, and it is not evidence against the break.

### 7. Why default-on was not landed: the routes that refuse the break

With the promotion applied, `make test` (Rocketlake avx2) reported 306 failed
and 14 errors. With it withdrawn, the guard alone passes (the gates are in the
guard commit). The failures split into three kinds:

1. **Routes that refuse a broken basis** now refuse every fed bs2 deck,
   because the break is on unless asked off. About 75 tests fail this way:
   - rotational symmetry's sector route ("the break is on one sector's wire
     only"), and everything built on it: kcl_nullspace's sector form,
     mirrors, off-axis, singular policy, the compact route and the fill
     report;
   - `port_sites` and `port_sites_swept` ("a moving point port would need
     its own break");
   - `rows=` crossing restriction, when a broken basis is partly covered.
2. **Speed routes that lose their premise** without refusing:
   - array_block sees two element shapes where it saw one (the break sits on
     the fed element only), so the lattice-FFT path and its counts move;
   - bs2 pair/image/remainder-plane/sweep reuse (2063, 2172, 2020, 1809)
     loses the identical-wire structure it keys on;
   - `test_bspline_own_readouts_1489` and the pair_reuse core size arrays by
     the unbroken basis: broadcast errors (8,) vs (9,).
3. **Answer pins that move**:
   - SG against bs2 (`test_sinusoidal_galerkin` and the sg_* files, about
     6.6e-2 against a 1.2e-2 pin);
   - the NEC-2 twins (sinusoidal bend, ld5 skin, ld runs);
   - `test_portal_differential`: the portal path against the in-process
     solve. The portal does not carry the break, so the two disagree. That
     is a ROUTE split, and it must be closed before default-on, not
     re-pinned;
   - the NEC-4.2 printout hand decks, and the degree-3 convergence premise
     (`test_bspline_degree3_883`).

Each kind needs a decision, not a re-pin:
- When the feature is on only by default, does a refusing route decline
  (slower, same answer as dense) or drop the break (fast, answer differs
  from dense)?
- Should array_block and the reuse paths learn the break?
- Should the portal carry it?

That is the promotion's remaining work, and the precedence rule is Steve's
call. The full promotion diff, with goldens and executables, is kept outside
the repo, so it can be re-applied once those are settled.
