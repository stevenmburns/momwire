momwire#1814 and momwire#1661 - LD cards that stack on one wire, LD -1 inside
a run of LD cards, and the loading table's LOCATION columns.

Invented decks, not EZNEC sessions: the 11-segment free-space dipole of
tests/fixtures/eznec_load_probes_1110/ (0183's), a second 11-segment wire
beside it for the addr_* decks, and a 3+3-segment pair for addr_small_* (a
lumped LD over a whole wire expands into one port per segment, and the
engine expands at most 8). N2_ and N42_ carry the same deck text.

The N2_ printouts are nec2c 1.3.1's (`nec2c -i m.nec -o m.out`), the N42_
printouts licensed NEC-4.2's, the release build nec42-release (sha256
5fc0d508e4cd0926...) on Haswell, run as `nec42-release m.nec m.out` with
OMP_NUM_THREADS=1. Each deck was copied, blank lines stripped, into a fresh
directory per run. Run 2026-12-17, black box, numbers only. The addr_*
decks also ran on the main-pre NEC-4.2 build of momwire#1661 (exe/nec42,
sha256 02c6fc87...): every printout matched the release build's but for the
timing lines.

Drive impedances (NEC-4.2; nec2c agrees to its printed digits unless noted):

  two_ld5                 LD 5 at 1e6 then 2e6 S/m on wire 1: 87.415 + j50.603,
                          with the LOADED TWICE note; the second card alone
                          (ld5_second_alone) is 84.079 + j47.911. The two
                          internal impedances ADD. nec2c: 87.282 + j50.619
                          against 84.035 + j47.916.
  ld5_structure_and_wire  LD 5 0 0 0 at 1e6, then LD 5 1 0 0 at 2e6: the same
                          answer as two_ld5 on both engines.
  two_ld2                 LD 2 at 50 then 30 ohm/m: the drive row of one LD 2
                          at 80 (ld2_sum_alone) to every digit, 103.37 +
                          j43.879, with the note.
  ld5_and_ld0, ld2_and_ld0, ld5_and_ld2
                          a wire material beside a lumped load on segment 8,
                          or two materials of different kinds: served, and the
                          note is printed (NEC-4.2 132.44 + j63.920, 102.95 +
                          j43.640, 138.31 + j63.448).
  ld0_then_clear          10 ohm on segment 8 then LD -1 in the same run:
                          148.53 + j37.578 with the note, where 10 ohm alone
                          (ld0_alone) is 89.451 + j45.044. The LD -1 clears
                          nothing and adds a load the table never prints.
  clear_between           10 ohm, LD -1, 20 ohm on segment 8: 163.47 +
                          j33.909, the issue's number.
  clear_opens_run         10 ohm on segment 8, GN, LD -1, 20 ohm on segment
                          3: 91.639 + j44.187, the 20 ohm deck alone
                          (ld0_seg3_alone). An LD -1 that opens a run clears.
  addr_*                  the loading table's LOCATION columns: a THRU of 0
                          prints as FROM (and loads that one segment), tag 0
                          prints blank, FROM and THRU both 0 print blank after
                          the tag, and tag, FROM and THRU all 0 print ALL, on
                          both engines, each in its own layout; nec2c prints
                          LD 2 / LD 3 as SERIES (PER METER) / PARALLEL (PER
                          METER).

tests/test_ld_stacking_1814.py holds them.
