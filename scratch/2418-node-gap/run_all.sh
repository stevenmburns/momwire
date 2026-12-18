#!/bin/bash
# momwire#2418: every bs2 / bs1 / razor2p row of the study, into results.jsonl.
# Run from this directory with the slot's venv python as $P.
set -u
P=${P:-python}
H=5,10,20,40,80,160,320
{
  for m in fs bur burl hom; do $P probe_ladder.py bs2 $m split $H; done
  $P probe_ladder.py bs2 bur one 4,10,20,40,80,160,320
  $P probe_ladder.py bs2 bur unfed 4,10,20,40,80,160,320
  for s in bs1 razor2p; do $P probe_ladder.py $s bur split $H; done
  $P probe_ladder.py bs2 fs split $H exact_kernel=True
  $P probe_ladder.py bs2 hom split $H,640 exact_kernel=True
  $P probe_ladder.py bs2 hom split 640
  $P probe_ladder.py bs2 hom split $H,640 extended_kernel=True
  for s in bs1 razor2p; do
    $P probe_ladder.py $s hom split 40,80,160,320,640
    $P probe_ladder.py $s hom split 40,80,160,320,640 exact_kernel=True
  done
  $P probe_ladder.py bs2 hom split 40,160 0.25,1,2
  $P probe_ladder.py bs2 hom split 40,160 0.25,1,2 exact_kernel=True
  $P probe_ladder.py bs2 bur split 40,160 0.25,1,2
  for sp in graded:25:16 graded:12.5:8 graded:3.125:2 graded:12.5:4 graded:3.125:1; do
    $P probe_ladder.py bs2 hom $sp 38
    $P probe_ladder.py bs2 hom $sp 38 exact_kernel=True
  done
  $P probe_ladder.py bs2 bur split 160,320 exact_kernel=auto
  $P probe_ladder.py bs2 hom split 160,320 exact_kernel=auto
} 2> run_all.err | grep '^{' > results.jsonl
