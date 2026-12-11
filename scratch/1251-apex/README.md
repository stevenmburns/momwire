# momwire#1251: razor2p sector routes on an apex (a two-end junction on the axis)

Invented decks: a vertical over buried-crossing or elevated radials, its top
carrying a small triangle whose inverted V meets on the axis with nothing
else there (`tests/test_razor_sector_apex_1251.py::_deck`; `probe.py apex`).

- `a4.jsonl`, `a1632.jsonl`: `probe.py apex N`, route vs dense at 4, 16 and
  32 radials, mast first / middle / last, rotational and partial. Every case
  serves (the mirror reading's run, one apex) within 7e-14 on Z and the
  coefficients; the base branch (feat/1251-hub-reref) declines every one.
- `plain.jsonl`: `probe.py 4 16 32` with `MAIN_SECTOR` set to
  feat/1251-hub-reref's `_razor_sector.py`: all 54 earlier decks
  bit-identical on Z, coefficients and printout, no apex counted.
- `timing.jsonl`: 8 threads, median of 3, quiet box (load < 0.5 read inside
  `flock -x`, `quiet.sh`):

  | deck | dense | rotational (C2) | partial (C2v) |
  |---|---|---|---|
  | r32a buried, mast first | 0.326 s | 0.248 s (1.31x) | 0.223 s (1.46x) |
  | r64a buried, mast first | 1.251 s | 1.027 s (1.22x) | 0.912 s (1.37x) |
  | r64aL buried, mast last | 1.429 s | 1.229 s (1.16x) | |
  | e64a elevated | 0.128 s | 0.112 s (1.14x) | 0.096 s (1.33x) |

  The V leaves the deck only C2 (C2v under partial), so the route solves
  half (a quarter) of it, against 1/32 or 1/64 on the same field without
  the V.
