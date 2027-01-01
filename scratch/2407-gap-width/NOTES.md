# A point port that stands for a stated gap width (momwire#2407, #2496, #2410)

Invented antennas. Every reference is a gap DRAWN at the stated width on a
mesh graded to it. The rule is `src/momwire/_feed_gap.py` (opt-in `feed_gap`).

| what | script | output |
|---|---|---|
| the offset D from the tube's integral | `canonical.py`, `make_table.py`, `make_smooth.py` | `table.log`, `smooth.log` |
| other candidates (source spread, break pair) | `candidates.py` | |
| bends, joints, radius steps | `lab.py`, `topo.py` | `topo.log` |
| near feeds, uneven knots | `off.py`, `uneven.py` | |
| drawn references, arms, the table | `common.py`, `refs_more.py`, `arms.py`, `judge.py` | `ref*_*.csv`, `arms_*.csv`, `judge.csv` |
| the report table | `final_table.py` | `final_table.log` |
| width sensitivity | `sens.py` | |
| loads, near feeds, currents, sweep, ladder | `ports.py` | `ports.log` |
| no exact kernel | `noek.py` | |
| heavy distributed loss (#2410) | `lossy.py`, `lossy_theory.py`, `lossy_rz.py`, `lossy_dialect.py`, `knotband.py`, `ekband.py` | the same names, `.log` |
| fixture decks, moves and references | `corpus.py`, `moves.py`, `toward.py`, `drawnref.py` | `corpus_*.jsonl` |
| antennaknobs catalog (its venv, this src) | `akcensus.py`, `akref.py`, `akmoves.py` | `ak_*.jsonl` |

`lossy_dialect.py` is what found that `exact_kernel="auto"` left a fed knot to
the thin-wire kernels between h/a 3 and 20 when the extended kernel was asked
for; `ekband.log` holds both sides of that change. The arms and references ran
with `exact_kernel=True`, `ports.py` with "auto", `noek.py` with False.
