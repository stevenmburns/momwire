# DRAFT (not filed): the Sommerfeld remainder evaluator loses digits at small R1, so cold fills run long

**Scope.** This is the shipped NEC-2-form evaluator: `_somm_kernel_core.cpp`, the lanes integrand in
`_somm_six_lanes_inline.h`, `_somm_below_six_inline.h`, and `six_below` in
`_contour_lanes_inline.h`. HCA3 found two defects and measured them against an independent
mpmath reference (REF-M, 30 digits). The Zin effect today is below 3e-8. The case for fixing them
is cold-fill time and robustness.

## 1. D1/D2 catastrophic cancellation

The kernels D1 and D2 (NEC eqs 154-155) are evaluated as a difference of two terms that nearly
cancel. Over one denominator they read:

    D2 = 2 k2^2 (k1^2 - k2^2) / [(g1 + g2)(k1^2 g2 + k2^2 g1) g2 (k1^2 + k2^2)]
    D1 = 2 (k1^2 g2 - k2^2 g1) / [(g1 + g2) g2 (k1^2 + k2^2)]

Each is algebraically identical to the shipped form and has no subtraction of near-equal values.
The cancellation matters wherever the contour runs at large |lambda|, which is small R1 in the
Bessel form. There, D2 carries relative noise of about 1e-8..1e-6.

**Symptom 1, accuracy.** The Bessel form at R1 = 10 um is off by 5e-5 (metric |dS|/|c1|).

**Symptom 2, cost.** The adaptive bisection never converges on noise, so it runs to its full
depth of 14. A small-R1 Bessel evaluation costs 100-185 ms instead of 0.14-0.4 ms.

## 2. The Hankel right tail's first panel sits on the k1 branch point

The right tail starts at d ~ 1.01 Re k1 + 0.99j Im k1, which is about 1.6 % of |k1| from the k1
branch point. Its first panel is one 24-point Gauss rule of length 0.5 kmax. Integrands 0 and 3
carry the 1/x^2 size of H1(2)(x)/x, which amplifies the panel's error by about 1/(k rho).

**Result.** Error falls as 1/R1 at shallow angles: 3.6e-6 at R1 = 1 mm, theta = 0. HCA2 measured
3e-8..2.7e-6 at R1 1-10 mm, theta < atan(0.5).

**Fix.** Grade the first step to min(0.5 kmax, distance from the start point to {k1, k2, 0}).
After that the shipped doubling applies.

## Measured effect of both fixes (env-gated in study/hca3-1209, MW_HCA3_EVFIX=3)

**Accuracy against REF-M:**
- at or below 1.3e-10 for R1 >= 1 mm
- at or below 1.2e-9 at 0.1 mm
- about 6e-9 at 10 um, in the Hankel form

**Cost.** A small-R1 Bessel evaluation drops from 100-185 ms to 0.14-0.4 ms. The extra panels the
graded tail adds are under 10 % of evaluations.

**Shipped Zin moves at most 2.8e-8 relative:**

| deck | razor2p | bs2 |
|---|---|---|
| rf16 | 9e-9 | 9e-9 |
| rf32 | 1.1e-8 | 1e-8 |
| sr32 | 1.1e-8 | |
| dip01 | 2.8e-8 | 2.5e-8 |
| sea16 | 1e-9 | refused (buried-capped-plan) |

Shipped grids keep their smallest rows at the mm scale, which is why the error never reached Zin.

**Cold fill (loaded box, T=8, indicative only):**

| deck | engine | before | after |
|---|---|---|---|
| rf32 | razor2p | 9.8 s | 6.35 s |
| rf32 | bs2 | 17.0 s | 13.1 s |

A quiet-box re-measure belongs in the PR.

## Proposed change

Adopt both fixes unconditionally (no env gate) in every evaluator copy: scalar, lanes, below,
and contour lanes.

Gates:
- the stable-path tripwire moves by design, so take the new bytes in one commit
- the slow lane
- a REF-M spot test at R1 = 1 mm, 0.1 mm and 10 um, at theta = 0 and theta = 0.45

The rho < 2h Bessel/Hankel switch can stay. It no longer guards accuracy, only cost.
