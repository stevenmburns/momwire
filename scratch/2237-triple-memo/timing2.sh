#!/bin/bash
# As run on Rocketlake: head in ~/mw-2237s6e, base 45cfbe28 in a worktree
# ~/mw-2237s6e-base2 sharing its compiled extensions, outputs under ~/s6e-rw.
# Paired, interleaved timing: base vs head, N=16/32, switch off/on, 2 repeats.
out=$HOME/s6e-rw/timing2.jsonl; PY=$HOME/mw-2237s6e/.venv/bin/python
uptime > $HOME/s6e-rw/timing2_ctx.txt
for rep in 1 2; do
  for N in 16 32; do
    for f in 0 1; do
      if [ $rep = 1 ]; then order="base head"; else order="head base"; fi
      for side in $order; do
        src=$HOME/mw-2237s6e; [ $side = base ] && src=$HOME/mw-2237s6e-base2
        (cd $src && env OMP_NUM_THREADS=4 PYTHONPATH=$src/src MOMWIRE_X_CROSS_TRIPLE_REUSE=$f $PY scratch/2237-triple-memo/run.py radial $N --tag ${side}_N${N}_f${f}_r${rep} >> $out 2>> $out.err)
      done
    done
  done
done
uptime >> $HOME/s6e-rw/timing2_ctx.txt
echo DONE >> $out.err
