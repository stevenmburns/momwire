# momwire#2274: NEC-5's power budget with a source at a network end

Black-box probes of licensed NEC-5 (Haswell `exe/nec5-ripplefix`, sha256
4f27b568…), 2026-12-19. Every deck in `decks/` is invented: two parallel
19-segment wires 2.5 m apart at 15.2 MHz in free space, with one `TL`, a
lossy `TL` (shunt admittances) or one `NT` between segment 7 of wire 1 and
segment 13 of wire 2. Each deck was run in a fresh directory, and each `.out`
beside it is NEC-5's printout. No NEC-5 source or manual was read. The rule
below is inferred only from these printouts and the 13 + 3 fixture printouts
in `tests/fixtures/nec5_network_sources_2099/` and
`tests/fixtures/nec5_series_ex/`.

- `gen.py` writes the `a*`-`e*` decks, `gen2.py` the `f*` decks and `gen3.py`
  the `g*` decks (run them inside `decks/`). The `g*` decks repeat the `f*`
  card orders with every `EX 0` a 1e-10 V probe at a loaded node, which is the
  mixed shape the NEC-5 seam serves. It refuses an `EX 0` generator beside an
  `EX 4`.
- `analyze.py <out>...` prints each budget beside the candidate sums.
- `fit.py <out>...` finds, for each deck, which source rows NEC-5 subtracts
  (`S`) to reach the loss its RADIATED POWER line implies.

## What NEC-5 prints

Notation: `Pin` is INPUT POWER, the sum of the ANTENNA INPUT PARAMETERS rows'
watts. `Σconn` is the sum of the connection-point powers, every point
included. That is the same as the printed table when it prints, and NEC-5
leaves the table out when every point carries an `EX 0`.

1. **NETWORK LOSS = Σ(held rows' watts) − Σconn**, where a source is HELD by
   this rule:
   - an `EX 0` is held exactly when its address is a network connection
     point (a `TL` or `NT` end);
   - an `EX 4` is held exactly when the nearest `EX 0` card above it in
     the deck is held, wherever the `EX 4` itself sits. An `EX 4` with no
     `EX 0` above it is never held, even at a `TL` end.

   With nothing held this reduces to the `−Σconn` the seam already prints.
2. **RADIATED POWER = Pin − NETWORK LOSS − WIRE LOSS** in every deck,
   whether or not the loss line prints. **EFFICIENCY = 100·RADIATED/Pin.**
   When the held rows outweigh what the network delivers to the structure,
   NEC-5 prints a NEGATIVE radiated power and efficiency.
3. The NETWORK LOSS line prints only when its value is positive. Negative
   values (`d01`, `d02`, `f02_tl`, `f07`, `f10_tl`) and exact zeros are
   omitted, and NEC-5 prints positive round-off crumbs (1e-17).

The evidence for card order (`fit.py` column `S` = subtracted, `-` = held):

| deck | cards in order | NEC-5 |
|---|---|---|
| `a01_tl_probe_then_ex4` | probe@TL end, EX 4 off | both held: NL = 19.005 W = Pin, RAD −4.865 |
| `a02_tl_ex4_then_probe` | EX 4 off, probe@TL end | EX 4 counted: NL ≈ 0, RAD 14.140 |
| `a03`/`a04` | probe@TL end and EX 0 off, either order | EX 0 off counted: NL ≈ 0 |
| `f02_*` | EX 0 off, EX 0@end, EX 4 off | EX 4 held |
| `f01_*` | EX 0@end, EX 0 off, EX 4 off | EX 4 counted |
| `f05_*` | EX 4 off, EX 0@end, EX 4 off | first EX 4 counted, second held |
| `f06_*` | EX 0@end, EX 4, EX 0 off, EX 4 | first EX 4 held, second counted |
| `d01`/`f07_*` | EX 4@network end first | counted: RAD = Pin + Σconn (capture 0027's 200 %) |
| `f04_*` | EX 0@end, then EX 4@the other end | EX 4 held |

The `b*` (NT) and `c*` (lossy TL) decks read the same rule with real
network loss in it. In `e*` an LD 5 shows WIRE LOSS entering only through
item 2.

EZNEC's gyrator current source is an `EX 0` on an `NT` end of its parked
wire, so the rule holds it. `decks/gyrator_current.nec5.out` is NEC-5's
printout of `tests/fixtures/eznec_gyrator_1134/gyrator_current.nec`, which is
one of our own decks. NEC-5 prints its efficiency as 100.00 %, and the seam's
old double count printed 200 %.

## Seam against NEC-5 after the change

razor2p: every deck the seam serves lands within 2e-3 of INPUT POWER on
RADIATED POWER and NETWORK LOSS, and within 0.2 points on EFFICIENCY. That
covers all of `a*`-`e*` but `d03`, all of `g*`, `f09`, and every fixture deck
in `nec5_network_sources_2099/` and `nec5_series_ex/`. The seam refuses `d03`
and the other `f*` decks, because they mix an `EX 0` generator with an `EX 4`.
bs2 follows the same rule (the same signs and the same lines present), and
its numbers sit a few percent from NEC-5's. That is the basis talking: bs2
lands just as far off on network-free decks such as
`nec5_series_ex/one_card`.
