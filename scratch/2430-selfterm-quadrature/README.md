# momwire#2430: bs2's same-edge (self-term) quadrature against h/a, 2026-12-22

The issue proposed choosing bs2's same-edge integration order from the
segment's length over radius, so that fat segments (small h/a) get more
points and converge to the right limit. This study measured that premise
before building anything. **The premise does not hold, so nothing was
built.**

momwire is origin/main `ecb6e877`, on Rocketlake `~/sh-23` with the avx2
build. All decks are invented, in free space at λ = 1 m.

## What the same-edge block is

The block is J = J_static + J_reg.
- **J_static** is closed form. It is the 1/R moments plus, under the extended
  kernel, the static part of its factor (`_seg_seg_static_moments`, `D_ek_moment`).
- **J_reg** is the smooth remainder (e^{-jkR} − 1)/(4πR), times the EK factor
  where that is on. It is integrated on a Gauss-Legendre product grid of
  `n_qp_pair_same_edge` points a side (default 4, C++ cap 8).

So J_reg is the only same-edge term with quadrature error. Under
`exact_kernel` the exact ring kernel replaces the coaxial pairs' moments
whole, and the same-edge order then drops out of Z completely.

## Answers

1. **The quadrature error grows with h/a. Fat segments are the easy case.**
   - The study is `rule_study.py`, tabulated in `rule.md`. It uses a uniform
     6-segment edge, max over the (p, q) moments and every pair, relative to
     the largest |J_total| of that moment, against order 48.
   - At order 4 the error is 5e-8 at h/a 0.25, 2e-6 at 1, 1.8e-5 at 3,
     2.9e-4 at 10, and 6e-4 from h/a 30 up. These are the kh = 1 worst cases.
   - The error scales as (kh)²: at kh = 0.1 every entry is 100 times smaller.
   - The cause is the k²R/(8π) term of the remainder. Its |u − v| kink on
     the diagonal is rounded only over a width a. A fat segment holds the
     whole rounded kink, so Gauss-Legendre converges geometrically there:
     2e-6 → 3e-10 → 1e-12 at n = 4, 6, 8 for h/a 1. A thin segment holds an
     unresolved kink, so convergence is algebraic, about n⁻²: 6e-4 → 2e-4 →
     1e-4 → 3e-5 at n = 4, 6, 8, 16 for h/a 100.
   - Raising the order is therefore a weak lever where the error lives, and
     no lever where the issue looked for it.
2. **Raising the same-edge order does not move a fat-wire limit**
   (`ladders.md`, `gb.md`, and the q16 against q4 census below). The
   ladders are a square loop (side 0.25 m, perimeter λ) and a 0.5 m dipole,
   both at a = 5 mm and 1 mm, from h/a 62 down to 0.31.
   - At every rung with h/a ≤ 3, |Z(q16) − Z(q4)|/|Z| ≤ 1.0e-7, and that is
     with the exact kernel forced off.
   - The default `exact_kernel="auto"` engages below h/a 3. There the order
     makes no difference above rounding: 2..16 agree to about 1e-12.
   - The largest moves are at thin, coarse rungs: 6.8e-6 at h/a 50,
     kh 0.31. They shrink as (kh)² with the mesh.
3. **bs2's default already converges to the common limit on the fat
   decks.** These decks are point-fed, so B has no limit. Each halving adds
   the zero-width gap's 4 ln2 ωε₀a, as momwire#2418 and the solver docstring
   say. Every engine shows that rate:

   | engine | B step per halving / gap rate |
   |---|---|
   | bs2 | 0.99 |
   | razor2p | 1.00 |

   G is the quantity that converges. On the fat loop (a = 5 mm, h/a 1.56,
   0.78, 0.39) G reads:

   | engine | G (mS) |
   |---|---|
   | bs2 (auto) | 3.5546, 3.5566, 3.5591 |
   | razor2p | 3.5537, 3.5520, 3.5551 |
   | bs1 | 3.5550, 3.5573, before its own collapse |

   That is a common limit near 3.555 mS, and the engines agree to 0.1 %.
   - What does depart at small h/a is the **kernel**, not the quadrature.
     With the exact kernel off, bs2-EK adds 3.75 times the gap rate at h/a
     0.39, and the reduced kernel collapses outright (Z 18.6 − j69.5).
   - sin and bs1 collapse the same way at h/a ≲ 0.8.
   - `exact_kernel="auto"` (h/a < 3, momwire#1428) is the existing remedy,
     and it works on both geometries.
4. **Cost of raising the order** (`cost.py`, best of 3, Rocketlake at load
   average 34, so treat these as indicative):

   | deck | order 2 | order 4 | order 8 | order 16 |
   |---|---|---|---|---|
   | thin dipole, a = 0.1 mm, 320 segments | 0.057 s | 0.089 s | 0.169 s | 7.2 s |
   | fat loop, 4 × 64 segments, auto | 0.130 s | 0.118 s | 0.084 s | 0.72 s |

   Order 16 is above the C++ cap of 8 and runs in numpy. On the thin dipole
   the move from order 4 to 16 is 1.9e-9 relative.

## Decision

- **No change to the default and no Feature.**
  - The issue's rule would key on h/a. The quadrature error that rule targets
    is already below 1e-7 at h/a ≤ 3, and it is exactly irrelevant where
    "auto" runs the exact kernel.
  - A rule raising the order for fat segments would cost fill time and move
    nothing.
  - The fat-wire departures the issue saw belong to the thin-wire kernel. The
    exact kernel's "auto" already handles them.
- **Recommend closing #2430 with this measurement.**

## Follow-up (not built; it moves thin-wire defaults, so it is Steve's call)

- **The thin, coarse self term.** On thin wires at coarse meshes the
  same-edge order-4 error reaches a few ×1e-6 of Z. The thin dipole reads
  6.8e-6 at kh 0.31, h/a 50. The 0.5 m, 0.1 mm dipole at 6 segments
  (h/a 833, kh 0.52) reads 7.4e-6 from order 4 to order 32: 78.23936 against
  78.24003 Ω. The command for that row is
  `for q in 2 4 8 16 32; do ladder.py dipole bs2 0.1 6,10,20,40 True n_qp_pair_same_edge=$q; done`. That is above the 1e-6 last-digits line.
- It converges only algebraically in the order, so more points is the wrong
  fix.
- The right fix is to take the k²R/(8π) term's moments in closed form, as
  the static ones are already, and leave a remainder that is smooth on the
  diagonal.
- That would move every thin-wire answer at coarse meshes, beyond last
  digits. So it would be an opt-in Feature, judged on mesh ladders where
  the coarse rungs should move toward the limit.

## Files

- `rule_study.py` → `rule.jsonl` and `rule_table.py` → `rule.md`: the
  quadrature-error study, by kernel, h/a, kh and order.
- `ladder.py`, `run_ladders.sh` → `ladders_loop.jsonl` and
  `ladders_dipole.jsonl`. Two lanes, 3 GB each, 32 s.
- `ladder_table.py` → `ladders.md` gives Z per rung and an Aitken column.
  The Aitken column is meaningless on a point-fed fat ladder, because X does
  not converge.
- `gb_table.py` → `gb.md` gives G and B per rung, and B's last step in gap
  rates.
- `cost.py` → `cost.jsonl`: the timing.
