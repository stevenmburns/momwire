# Near field over Sommerfeld ground vs a direct Sommerfeld integral

A reusable, engine-independent check of the NE/NH tables an engine prints over
a lossy half-space (`GN 0`, NEC-5 dialect). It is the check that exposed a
23-28 % ground-part error in licensed NEC-5's near field (antennaknobs,
2026-12-29), and it holds momwire's own near field to the same bar.

## Files

| file | what |
|---|---|
| `mkdecks.py` | writes the invented decks: one vertical wire, a = 0.5 mm, 136 segments, 28.57 MHz, fed at segment 60, `GN 0 0 0 0 13 0.005` (and a free-space twin), `NE`+`NH` along x=0, y=6 m, z = 0.05..12.05 m. Three cases: wire z = 7-9.65, 4-9.65, 4-6.65 m. |
| `run_engines.py` | `run_engines.py <basis> w1_*.nec` runs them through `momwire.dropin.nec5` (`render(text, basis=...)`), writing `<deck>.<basis>.out`. |
| `truth.py` | the check. `truth.py <suffix>...` reads `w1_somm_<case>.<suffix>.out` (any engine's printout, licensed engines' included). |
| `api_check.py` | the same comparison below the printout floor: momwire's `_near_readout.near_field_at` called on a KNOWN current, over z up to 40 m and any rho. |
| `band_scan.py` | pointwise ground-part error vs h = z + z', to locate a band edge. |

## The method (`truth.py`)

The wire's PRINTED segment currents, linear between segment centres and zero at
the wire ends, radiate. Along the line x=0, y=6 m:

- direct part: closed-form Hertzian-element fields;
- ground part: the reflected Sommerfeld integrals by direct quadrature,
  with h = z + z', g2 = sqrt(l^2 - k^2), g1 = sqrt(l^2 - eps_c k^2) and the TM
  coefficient R = (eps_c g2 - g1)/(eps_c g2 + g1):

      Ez^r   = Idl/(4 pi j w eps0) Int R l^3/g2 e^{-g2 h} J0(l rho) dl
      Erho^r = Idl/(4 pi j w eps0) Int R l^2    e^{-g2 h} J1(l rho) dl
      Hphi^r = Idl/(4 pi)          Int R l^2/g2 e^{-g2 h} J1(l rho) dl

  (from Pz^r = Idl/(4 pi j w eps0) Int R l/g2 e^{-g2 h} J0 dl with
  Ez = (k^2 + dz^2)Pz, Erho = dz drho Pz, Hphi = -j w eps0 drho Pz; e^{+jwt}).
- integrator check, printed per case: R = 1 reproduces the image elements at
  -z' for all three components (3e-13 at rho = 6 m; quadrature converged to
  2e-11 against 4x the nodes at rho = 30 m).

The ENGINE's ground part is its NE/NH (Sommerfeld deck) minus the direct field
of that engine's OWN printed currents, compared with the integral over those
same currents, so a current difference between engines cannot pass for a
ground-field error. On this line Erho = EY and Hphi = -HX. Constants are NEC's:
c = 299.8 MHz m, eps_c = eps_r - j sigma lambda 59.96.

### The printout floor, and the PEC control

Five printed digits and the linear-between-centres current shape put a floor
of ~1e-3 under the printout route, rising with h. Running the same decks with
`GN 1` (PEC: the ground part is the exact image, no Sommerfeld term) through the
same harness gives Ez rel L2 2.2e-4..8.8e-4, and 0.3e-3..2.2e-3 for h >= 15.5 m,
which is the same floor. A ground part within ~2x of that floor is a pass;
the NEC-5 failure it catches is 30-300x above it. `api_check.py` removes the
floor by feeding momwire a known current.

## Results (momwire 3ded6f80, 0.111.0; rocketlake)

Printout route, rho = 6 m, ground-part rel L2 (worst pointwise in brackets):

| engine | case | Ez | Erho | Hphi |
|---|---|---|---|---|
| razor2p | 7-9.65 | 8.3e-4 (3.0e-3) | 2.9e-4 (9.1e-4) | 7.1e-4 (2.4e-3) |
| razor2p | 4-9.65 | 7.2e-4 (2.5e-3) | 2.8e-4 (1.1e-3) | 6.9e-4 (2.3e-3) |
| razor2p | 4-6.65 | 4.8e-4 (1.3e-3) | 2.3e-4 (6.7e-4) | 5.3e-4 (1.3e-3) |
| bs2 | 7-9.65 | 6.8e-4 (2.8e-3) | 2.2e-4 (7.8e-4) | 5.6e-4 (2.0e-3) |
| bs2 | 4-9.65 | 1.5e-3 (4.2e-3) | 5.6e-4 (1.7e-3) | 1.3e-3 (3.6e-3) |
| bs2 | 4-6.65 | 4.1e-4 (1.3e-3) | 2.0e-4 (6.7e-4) | 4.6e-4 (1.1e-3) |
| sg | 7-9.65 | 1.4e-3 (4.4e-3) | 4.9e-4 (1.3e-3) | 1.1e-3 (3.3e-3) |
| sg | 4-9.65 | 1.3e-3 (3.8e-3) | 4.6e-4 (1.5e-3) | 1.2e-3 (3.1e-3) |
| sg | 4-6.65 | 8.3e-4 (1.9e-3) | 4.0e-4 (1.1e-3) | 8.1e-4 (1.7e-3) |
| NEC-5 2523 (unpatched) | 7-9.65 | 8.2e-2 (2.8e-1) | 2.2e+0 (3.3e+0) | 3.2e-2 (1.3e-1) |
| NEC-5 2523b (patched) | 7-9.65 | 1.1e-3 (3.2e-3) | 3.8e-4 (1.1e-3) | 8.4e-4 (2.5e-3) |

API route (`api_check.py`, a fixed bs2 current, z to 40 m, h to 48 m = 4.6 lambda),
ground-part rel L2 / worst pointwise over the three cases:

| rho | Ez | Erho | Hphi |
|---|---|---|---|
| 6 m | <= 2.0e-4 / 1.1e-3 | <= 7.7e-5 / 9.7e-5 | <= 2.3e-4 / 4.3e-4 |
| 30 m | <= 6.6e-4 / 1.5e-3 | <= 2.9e-4 / 7.6e-4 | <= 4.8e-4 / 1.2e-3 |
| 100 m | <= 1.3e-4 / 2.0e-4 | <= 2.7e-4 / 1.4e-3 | <= 1.5e-4 / 2.2e-4 |

At rho = 30 m `band_scan.py` shows the error rising smoothly from 6e-5 to
1.4e-3 (of max |Ez^r|) as h passes 1.5 lambda (theta = asin(h/R1) passes ~30 deg),
peaking at h = 1.9 lambda and falling to 1e-4 by 2.4 lambda. That is consistent
with crossing from `SommerfeldGrid` region 3 (theta < 30 deg, dtheta 5 deg) into
region 4 (theta > 30 deg, dtheta 10 deg); not confirmed by refining the grid. It
is interpolation-level (the class docstring's 1e-3 bar), not a defect.

## Re-running

    python mkdecks.py
    for b in razor2p bs2 sg; do python run_engines.py $b w1_*.nec; done
    python truth.py razor2p bs2 sg
    python api_check.py 6 30 100     # ~4 min, most of it at rho = 100 m
    python band_scan.py 30

Printouts are not committed. Licensed NEC-5 is a black box: run its binary on
the same decks (`<binary> deck.nec deck.<suffix>.out`) and pass the suffix.
