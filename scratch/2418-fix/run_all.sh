#!/bin/bash
# momwire#2418 fix: every ladder row, into ladders.jsonl. Run from this
# directory with the slot's venv python as $P.
set -u
P=${P:-python}
B=5,10,20,40,80,160,320
{
  $P probe_ladder_fix.py b300 bs2 $B,640 exact_kernel=auto
  $P probe_ladder_fix.py b300 bs2 $B,640 exact_kernel=True
  $P probe_ladder_fix.py b300 bs2 $B exact_kernel=False
  $P probe_ladder_fix.py b300 bs1 $B,640
  $P probe_ladder_fix.py b300 razor2p $B,640
  $P probe_ladder_fix.py b715 bs2 $B exact_kernel=auto
  $P probe_ladder_fix.py b715 bs2 $B exact_kernel=False
  $P probe_ladder_fix.py b715 bs1 $B
  $P probe_ladder_fix.py b715 razor2p $B
  $P probe_ladder_fix.py fs300 bs2 $B exact_kernel=auto extended_kernel=True
  $P probe_ladder_fix.py fs300 bs2 $B exact_kernel=False extended_kernel=True
  $P probe_ladder_fix.py fs300 bs2 $B exact_kernel=True
} 2> run_all.err | grep '^{' > ladders.jsonl
