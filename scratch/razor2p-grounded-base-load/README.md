# razor2p: a load on a grounded base segment, against licensed NEC-5 (momwire#2440)

Steve, 2026-12-18: "Razor2p should follow nec5 on answers, not always on
methods." Licensed NEC-5's loaded grounded monopole is not its own mirror
dipole (#2416: 2779.5 - j2567.6 against 2676.9 - j2552.0 at 11 segments);
razor2p read the mirror. This directory is the probe that found the rule.

Invented decks only. Licensed NEC-5 is `nec5-ripplefix` on Haswell (sha256
4f27b568bb35890bbe08cf7c67ce0661e251353f0e596289e004ba8f567e255b), run by
`run_nec5.sh` (each deck copied to `m.nec` in a fresh directory,
`OMP_NUM_THREADS=1`, under `flock -s ~/timing.lock`): a black box, decks in,
printouts out, numbers only. momwire: origin/main 2a4aa10a for "before".

## The rule

Over the PEC plane the grounded tent's ROW takes half its Galerkin load:
(h/6, h/12) on (grounded, first) where image theory gives (h/3, h/6). The
first tent's row is unchanged, (h/6, h/3), so the base block is no longer
symmetric. Nothing else moves.

- **One segment reads it directly.** With one unknown (the grounded tent),
  NEC-5's loading increment over Z_s*h is 0.166665 on LD 3 1e5, 0.166665
  on LD 3 1e4 and 0.16667 + 8e-7j on LD 2 (complex Z_s): h/6, half the
  image reading's h/3.
- **A free fit says the same at every mesh.** `fit.py` fits the four
  base-block coefficients (gg, gt, tg, tt)/h to NEC-5 on the base-only and
  whole-wire decks (14-16 per count): (2, 1, 2, 4)/12 at 2, 3, 11 and 21
  segments, worst residual 4e-5 to 6e-5 (the printout's rounding). A
  SYMMETRIC fit (gt = tg) cannot read them: residual 6e-5 to 1e-2 and the
  coefficients drift with the mesh.
- **Lumped loads at the ground node were already NEC-5's**, at full value
  (LD 0, 1, 4; 0.0000-0.008 %), and are untouched.
- **Sommerfeld (GN 2) keeps the whole real half.** razor2p's unloaded
  contact deck is 2.7-3.3 % off NEC-5 over GN 2, so the comparison is the
  loading increment: 0.05-1.5 % on the image reading, up to 47 % on the
  halved row (25 % on the base-fed LD 3 decks the fixtures keep). The
  halving is the PEC plane's only.
- **The MININEC-type ground (GD) follows PEC.** NEC-5 prints the same drive
  impedance with `GD 0,0,0,0,13.,.005` as with `GN 1` on six loaded and
  unloaded decks (`d_gd/`), and the dialect gives razor2p a perfect plane
  for GD, so the halving applies there too: 0.0000-0.0049 % after.

## Probe table (`table.py`, drive impedance relative to NEC-5)

| family | decks | moved | before (image reading) | after |
|---|---|---|---|---|
| `d_pec/` vertical, LD 2/3/5 and LD 0/1/4, 1-41 segments, two feeds | 346 | 181 | up to 95 % (n >= 2) | 0.0081 % worst moved deck, n >= 2 |
| `d_shape/` slant, top-down, inverted L, pair, mix, sigma sweep | 81 | 48 | up to 33 % | 0.0078 % |
| `d_somm/` GN 2 | 102 | 0 | (unchanged) | (unchanged) |

`t_*_2.json` hold, per deck, NEC-5's Z and razor2p's on the tree before
(column 0) and with the rule seamed in (column 1, `r2p.py`);
`t_*_after_py.json` the tree after the fix, which equals column 1 bit for
bit (and the somm column 0). The fixture subset and its table are
`tests/fixtures/razor2p_grounded_base_load_2440/README.txt`.

Two residuals that are not the rule's:

- **n = 1** (`n1_*`): the unloaded one-segment vertical is itself 0.033 %
  off NEC-5, so its loaded decks read 0.0006-0.033 %.
- **NEC-5 misplaces a lumped load on a 2-segment grounded wire.** `n2_*_Lg*`
  and `n2_*_L14` (and `d_q2/down2_*`): an LD at the ground node answers as
  if it were at node 1, and an LD at node 1 either as if at the ground node
  (wire written up from the ground) or not at all (wire written down to it:
  `down2_L1` prints the unloaded impedance exactly). From 3 segments up,
  and on 2-segment wires off the ground (`d_q2/fs2_*`), NEC-5 places them
  where razor2p does. A node-address anomaly of the binary on that one
  shape, not a loading rule; razor2p does not copy it (a lumped load is
  not touched by this change), and those decks stay 32 % to 1090 % apart.

## Files

- `gen_probe.py <dir> pec|somm`, `gen_probe2.py <dir>` write the decks;
  `d_q2/` is the hand-written two-segment address probe, `d_gd/` the GD
  variants of six `d_pec/` decks.
- `run_nec5.sh <decks> <outs>`; `parse_out.py <outs> <json>` reads each
  printout's drive impedance into `n5_*.json`. The raw printouts are not
  kept here (the fixture dir keeps 55 of them); `n5_*.json` are their
  numbers.
- `r2p.py`: razor2p through the NEC-5 dialect's shell, with a seam that
  reweights the grounded base block (3 or 4 coefficients).
- `table.py <decks> <n5.json> <out.json> [coefs ...]`, `fit.py`.
