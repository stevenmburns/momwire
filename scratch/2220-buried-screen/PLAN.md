# momwire#2220 study: bs2 17 % off NEC-4.2 on the detached buried screen (d2)

Registered 2026-12-19, BEFORE any run in this directory. Amendments are
committed before the runs they govern and are marked as such.

## The deck, and what is already known (read, not run)

d2 = `tests/fixtures/near_buried_1653/d2_elev_screen.nec42.nec` (invented,
decks.py of #1653): a 10 m vertical, 15 segments, bottom end OPEN at z = +1 m,
fed by `EX 0 1 1` (segment 1 = the BOTTOM segment, centre 0.333 m from the
open end); 8 detached 5 m radials at z = -0.15 m; Sommerfeld soil 13 /
5 mS/m; 7 MHz; a = 1 mm.

Committed NEC-4.2 printout: Z = 51.308 - j9627.7, i.e. Y = 5.54e-7 +
j1.0386e-4 S. The feed sits 0.333 m from an open end, so the antenna's own
admittance is tiny (|Y| ~ 1e-4 S, about 100x a resonant feed's).

From the code (read before registering): on the NEC-4.2 slot the `bs2` entry
is `BSplineSolver(exact_kernel="auto")` with the class default
`feed_model="point"`: a DELTA gap at the named arclength (the segment
centre), which on bs2's knot grid is MID-CELL. sinusoidal (and, as far as a
black box shows, NEC-4.2) use the segment-wide gap, E = V/Delta uniform over
segment 1 (NEC's Eq 187 convention; `BSplineSolver(feed_model="segment")` is
bs2's spelling of the same source).

## Hypotheses

(a) Mesh convergence. bs2 is slow on this deck and converges toward
    NEC-4.2's / sinusoidal's answer as the mesh refines.

(b) Detached geometry. The screen not touching the feed wire (or its
    distance from the wire end, in radii) routes bs2 through a buried-only
    path (crossing table, buried quadrature order, exact kernel at buried
    gaps #2418, node-gap seam at a buried feed) that is wrong here.

(c) The dielectric half-space kernel at the screen's depth is wrong for bs2.

(d) The feed spelling. Two sub-hypotheses:
    (d1) bs2's mid-cell point delta gap and the dialect's segment-wide gap
         are DIFFERENT SOURCES; their difference is an admittance of the
         order of a gap capacitance (~1e-5 S, estimated from w*eps0*a*ln(h/a)
         x a few), which is ~0.1 % of a resonant feed's admittance but ~15 %
         of this feed's. Nothing about burial is involved.
    (d2) #2360-like: the knot delta gap converges slowly near a buried wire.
         (Here the fed wire is NOT buried, so d2 predicts nothing unless the
         screen matters, which (b)/(c) test.)

My prior, stated: (d1). It is the only hypothesis that explains why
sinusoidal, which shares every buried kernel route with bs2 except the basis
and the source, sits at 0.17 %.

## Measurements (one thing varied at a time; |dZ/Z| and dY in S vs NEC-4.2
## of the SAME deck, plus vs bs2/sinusoidal converged values)

Engines: bs2 (slot default, point gap), bs2 feed_model="segment", sinusoidal,
razor2p where the feed can be placed on a knot, NEC-4.2 (black box, a fresh
directory per deck, deck in / printout out).

M0  Reproduce: d2 through the slot (bs2, sinusoidal) and NEC-4.2.
    Pass: bs2 ~1.7e-1, sinusoidal ~1.7e-3 (the issue's numbers).

M1  (d1, the one-knob test) d2 with bs2 feed_model="segment", nothing else
    changed. CONFIRMS d1 if |dZ/Z| vs NEC-4.2 drops to <= 2e-2 (the other
    buried decks' band). REFUTES d1 if it stays >= 1e-1.

M2  (b, c) the same vertical and feed with the environment varied, each
    alone: (i) screen removed (vertical over bare Sommerfeld soil);
    (ii) free space, no ground, no screen; (iii) screen kept, soil replaced
    by a perfect ground at z = 0 is not possible with buried wires, so
    instead (iii) soil eps_r 13 -> 2, sigma -> 1e-4 S/m.
    CONFIRMS b/c if the bs2 gap collapses (< 2e-2) when the screen or the
    soil is removed. REFUTES b/c (and supports d1) if bs2's gap stays
    ~1e-1 in FREE SPACE with no buried wire at all.

M3  (d1, position) d2 with the feed moved to the vertical's centre segment
    (EX 0 1 8). d1 predicts the gap falls to the 1e-3..2e-2 band, because
    |Y| there is ~1e-2 S and the same ~1e-5 S source difference is ~0.1 %.
    Report dY in S alongside: d1 predicts dY of the same ORDER at both feed
    positions.

M4  (a) mesh ladder at a FIXED physical feed (the segment centre 0.333 m
    from the open end): N = 15, 45, 75, 135 (feed seg 1, 2, 3, 5), radial
    segments scaled by the same factor (10, 30, 50, 90). Engines: bs2 point,
    bs2 segment, sinusoidal, NEC-4.2. Note the segment gap's width shrinks
    with N, so the segment-gap source is itself N-dependent; the point gap
    is the fixed physical source. Predictions under d1:
      - bs2 point converges to its OWN limit (a delta gap at 0.333 m), with a
        log-slow drift in B (the delta gap's gap capacitance grows like
        ln(h/a) as the basis resolves it).
      - bs2 segment, sinusoidal and NEC-4.2 track each other at each N, and
        all three move toward bs2-point as the gap narrows.
    CONFIRMS a (bs2 slow, converging to NEC-4.2's answer) if bs2-point's
    Z moves toward NEC-4.2's N = 15 value and NEC-4.2's own Z stays put
    (< 2e-2) along the ladder. Under d1 the opposite: the gap closes mainly
    because the segment-gap REFERENCES move toward bs2-point as the gap
    narrows, while bs2-point stays within a few % of its N = 15 value.
    razor2p on a knot at 0.333 m needs N = 30k (a knot there); run it at
    N = 30, 90 through the native API with a knot feed as a fourth engine
    (a delta gap on a knot).

M5  (b detail) only if M2 implicates the screen: vary the vertical's bottom
    height (1 m -> 0.3 m) and the screen depth (-0.15 -> -0.5 m), and
    record which bs2 routes are taken (exact_kernel resolution, crossing
    table, buried quadrature) from the solver's own flags.

M6  NEC-5 seam cross-check (the issue's "prior art" bullet): d2's .nec5.nec
    through bs2 and razor2p vs the committed NEC-5 printout. Under d1 the
    NEC-5 dialect feeds at a node (a delta gap on a knot for bs2), so bs2
    should agree with NEC-5 to the 1e-3..1e-2 band there.

## Verdict rule

- d1 confirmed if M1 closes the gap AND M2(ii) keeps the gap in free space.
  Then the deck exposes no buried defect: it is a source-model mismatch,
  magnified by a high-impedance feed, and "correct" depends on which source
  the deck means. Under the NEC-4.2 dialect the deck means the segment gap.
- b/c confirmed if M2 removes the gap with the screen/soil.
- a: report which engine converges where from M4; the converged answer for
  a delta gap at 0.333 m is bs2-point's limit (if it has one) and razor2p's.

## Amendment 1 (2026-12-19, after the NEC-4.2 runs, BEFORE any momwire run)

Declared, not hidden: the NEC-4.2 black-box runs of M0, M2, M3 and M4
(x1, x3, x5, x9) came first, because they need no momwire build. Seen:
d2_base reproduces the committed printout exactly (51.3079 - j9627.74);
NEC-4.2's OWN Z moves strongly along the fixed-feed ladder (B = 1.039,
1.348, 1.414, 1.463 e-4 S at x1, x3, x5, x9), and the vertical alone in free
space moves the same way (1.030 -> 1.453 e-4). Added after seeing x9, as an
extension of M4: NEC-4.2 at x15 (d2) and x15, x27 (free space), and the same
rungs for the momwire engines.

New predictions, registered before any momwire number:

P-A1. bs2-point's x1 Z sits CLOSER to the fixed-feed converged limit (the
      common value the engines approach at x15-x27) than NEC-4.2's x1 does;
      the 17 % is mostly NEC-4.2's (and the segment gap's) x1 error.
P-A2. The same 17 % (within a few points) appears on the free-space vertical
      with no screen and no ground (M2 ii). Refutes (b) and (c) if so.
P-A3. bs2seg and sinusoidal track NEC-4.2 within 2e-2 at every rung (same
      source model), so the gap at x1 is a SOURCE-MODEL difference that
      closes as the segment gap narrows.

## Amendment 2 (2026-12-19, after M0-M4 and M6, BEFORE the runs it governs)

Seen so far (results.md): the 17 % is the same in free space with no screen
and no ground (b, c refuted); bs2seg does NOT track NEC-4.2 (9.7 % at x1),
so P-A3 fails for bs2seg and M1 does not confirm d1 as registered. On the
NEC-5 seam, bs2 at a knot gap 0.333 m from the open end sits near the common
limit already at N = 30 (B 1.524e-4) where the slot's mid-cell point gap at
N = 45 reads 1.393e-4. The NEC-5 seam CUTS a bs2 wire at an addressed node
(`_CUT_SPELLING`, a node gap: the spline is C0 there), the NEC-4.2 slot does
not (a delta gap inside a C1 spline).

New hypothesis (e): bs2's error here is the UNCUT gap: a C1 spline cannot
carry the jump in dI/ds a delta gap imposes, so the gap's charge is smeared
over the neighbouring cells. Near an open end, where the feed admittance is
small, the smear is a large fraction of it. This is #2360's mechanism
(uncut knot gap slow, cut stable), without a buried wire.

M7. Same N = 30 mesh, same physical point (a knot 0.333 m from the open
    end), the only change being cut vs uncut: bs2's point gap on the uncut
    knot (the slot's build_solver path with the feed arclength set to the
    knot) vs the NEC-5 seam's cut node gap. Ladder N = 30, 60, 90, 150.
    CONFIRMS (e) if the uncut lane at N = 30 sits >= 5 % in B below the cut
    lane and converges toward it slowly (sublinear in h); REFUTES (e) if the
    two agree within 1 % at N = 30.
