# NEC-2D's printout of a run with several RP, NE and NH cards (momwire#1611)

Twelve invented decks and what NEC-2D prints for each, blank lines included.

- **Engine:** `nec2dx.f`, LLNL's NEC-2D (double precision 6/4/85, a US
  government work in the public domain), from the necpp source tree's
  `src/testharness/FORTRAN`, built with
  `gfortran -std=legacy -w -O0 -fno-automatic -finit-local-zero`. `-O1`
  miscompiles it here: every deck stops at a SEGMENT CONNECTION ERROR.
- **Run as:** `nec2dx <name>.deck <name>.out`, captured 2027-01-01.
- **Read by:** `tests/test_nec2d_further_tables_1611.py`, which compares
  layouts (each text token's column, each number's field), not digits.

`sweep_*` decks carry a three-frequency `FR`. There NEC-2D leaves an `NE` or
`NH` card for the next execute card, which runs the sweep and prints the near
field at every frequency.
