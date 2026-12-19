# Sources at network ends and across one cut (momwire#2095-#2098)

Hand-written decks with invented geometry: two parallel 19-segment wires
2.5 m apart at 15.2 MHz in free space, or two 9-segment wires meeting at one
cut. Each `.out` is the licensed NEC-5's printout of the deck beside it (our
Linux build, run as a black box in a fresh directory per deck, 2026-12-06).
`tests/test_nec5_network_sources_2099.py` gates them; each is also a fixture
deck of the executables' corpus gate.

| deck | what it pins |
|---|---|
| `tl_end_pair.nec` | #2095: 1 V and 1e-10 V `EX 0` at one `TL` end (SimNEC's port pair) |
| `tl_end_three_cards.nec` | #2095: three complex `EX 0` at one `TL` end: the connection row prints the FIRST card's volts, every source row the one current |
| `nt_end_pair.nec` | #2095 at an `NT` end |
| `tl_end_pair_loaded.nec` | #2095 with an `LD 4` on the node and a crossed (`Z0 < 0`) line |
| `tl_end_probe_pair_ex4.nec` | #2095 + #2097: two 1e-10 V probes at a loaded `TL` end beside an `EX 4` |
| `probe_loaded_tl_end.nec` | #2097: one probe at a loaded `TL` end beside an `EX 4` at the line's other end |
| `probe_loaded_nt_end.nec` | #2097 at an `NT` end, the `EX 4` off the network |
| `cut_pair.nec` | #2096: an `EX 0` on each side of one straight cut |
| `cut_pair_one_card_sum.nec` | the control: one card carrying `cut_pair`'s summed volts |
| `cut_pair_bent_reversed.nec` | #2096 at a bend whose second wire runs INTO the cut (`2,9`, not `2,-1`) |
| `cut_pair_loaded.nec` | #2096 with an `LD 4` on one side |
| `order_two_tl.nec` | #2098: two `TL` cards, an `EX 0` on one end of each: the points without one print first |
| `order_all_points_driven.nec` | #2098: an `EX 0` at every connection point: no connection-point table |
| `order_ex4_above_tl_end_probe.nec` | #2274: `probe_loaded_tl_end` with its two cards swapped: the `EX 4` above the probe feeds the structure |
| `order_ex4_either_side_of_tl_end_probe.nec` | #2274: an `EX 4` above a `TL`-end probe is counted and one below it is held |
| `order_ex4_at_tl_end_above_probe.nec` | #2274: an `EX 4` at a `TL` end with no `EX 0` above it is counted (efficiency over 100 %) |
| `order_nt_end_probe_above_ex4_at_far_end.nec` | #2274: an `EX 4` at the far `NT` end below a held probe is held |

What NEC-5 prints, observed:

* A repeated `EX 0` at a `TL`/`NT` end: the network's end is held at the
  first card's volts and the later cards drive the wire's gap in series, so
  the structure sees the sum. Every card's row prints one current, antenna
  plus network; the connection row prints the first card's volts and the
  structure's current.
* An `EX 0` on each side of one cut: one row per card under its own address,
  every row the current of the summed volts (`cut_pair` and
  `cut_pair_one_card_sum` print the same current).
* A 1e-10 V probe at a loaded network end beside an `EX 4`: the line's end is
  held at the probe's volts with the `LD` in series with the wire; the drive
  row moves by ohms against the same deck without the probe.
* The connection-point table lists the points carrying no `EX 0` first, then
  those carrying one, each in card order; with an `EX 0` at every point there
  is no table.

The power budget (momwire#2274, probes in `scratch/2274-power-budget/`):

* An `EX 0` whose address is a connection point is HELD: its row is not
  counted as feeding the structure. An `EX 4` is held when the nearest `EX 0`
  card above it is held, wherever the `EX 4` itself sits.
* `NETWORK LOSS` = the held rows' watts − Σ(connection-point powers, every
  point, printed or not); `RADIATED POWER` = `INPUT POWER` − `NETWORK LOSS` −
  `WIRE LOSS`; the `NETWORK LOSS` line prints only when it is positive.
* Held rows can outweigh the structure's share: `probe_loaded_tl_end` and
  `tl_end_probe_pair_ex4` print a radiated power of −4.8650 W and an
  efficiency of −25.60 %.

Re-running these decks through NEC-5 on 2026-12-19 reproduced every printout
except for its round-off crumbs: a `NETWORK LOSS` line of order 1e-17 W, and
the last digit of a 1e-10 V probe's connection-point impedance.
