# momwire#2477: the Hankel tails' stop, measured

Base 6670b867. Digits = -log10(max_k |dS_k| / max_k |S_k|) against REF-I
(`ref2309_REF-I.json`, Haswell `~/oracle-2309`; its Hankel-form points are
`tests/fixtures/somm_tail_tol_2477/reference.json`).

## Candidates (`candidates.py`, Python twin, 135 Hankel points, rtol 1e-6)

| stop | worst digits | tail panels | extra | points worse |
|---|---|---|---|---|
| base: rtol x head's peak | 3.01 | 7104 | - | - |
| k2R1: rtol x min(1, k2 R1) x peak | 6.37 | 9135 | 2031 | 0 |
| k1R1: rtol x min(1, abs(k1) R1) x peak | 6.15 | 8479 | 1375 | 0 |
| runjoint: both tails stop together on their joint sum | 6.18 | 7976 | 872 | 1, by 0.03 |
| **sep3 (built)**: each stops on the joint sum, capped at its own scale | 5.99 | 7618 | 514 | 0 |

The k R1 scalings overshoot by a ground-dependent amount (9.2 digits on wet80
at 1e-5 lambda against 7.3 on poor4) and add panels at R1 >= 0.01 lambda,
where the grid's nodes are and nothing was lost.

## Result

- `refi-before-after.md`: all 225 points at rtol 1e-6 / 1e-9 / 1e-12, C++ route.
- At rtol 1e-12 the C++ Hankel form sits on an R1-independent ~11.3-12 digit
  floor at theta 0 and 0.1, also at R1 >= 0.01 lambda where nothing changed;
  eight points move down by at most 0.03 digit inside it. The Python twin
  (scipy's Hankel functions) reads >= 11.95 there, none worse.
- `random_sweep.py`: 4800 random (ground, R1 1e-5 to 15 lambda, theta) against
  the same code at rtol 1e-12: worst 2.90 -> 5.96 digits, none worse.
- `grid_nodes.py`: 4 to 915 nodes of a production grid move, each by at most
  6e-7 relative. The worst node error (1.5e-6 to 2.0e-6) does not: no grid has
  a Hankel node under 6.25e-4 lambda.

## Cost (`grid_time.sh`, Haswell, otherwise idle, ABBA; `haswell-timing.txt`)

Cold grid fill, 1 thread, five grounds, r1_max 0.5 and 5 lambda: +0.1 to
+0.8 %. One Hankel evaluation at rtol 1e-6: +22 % at 1e-5 lambda, +3.5 % at
1e-3, +0.4 to +1.0 % at >= 1e-2. The 4-thread single-evaluation rows are noise
(an OpenMP wake for one point).

## The Bessel form's ~4e-11 at 10 um (`bessel_floor.py`, not fixed here)

It is the adaptive bisection's depth cap, `_ADAPT_DEPTH = 14`. The first
segment runs 0 -> (1 + i)/max(rho, h), so resolving the k-scale structure at its start
takes log2(1/(k R1)) ~ 19 halvings at k R1 = 1.5e-6. At depth 18: 4.1e-11 ->
2.2e-14 and 3.6e-11 -> 4.5e-15 on average ground, 2.3e-12 -> 2.4e-14 and
2.0e-12 -> 5.1e-15 on sea; 22 and 26 change nothing further.

## The other families (`other_families.py`)

Neither cancels: the largest piece over the answer, R1 1e-5 to 1e-2 lambda, is
at most 0.86 for the below family's head and 3.6 for the near-interface rays.
