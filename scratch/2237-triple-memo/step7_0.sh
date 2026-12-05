#!/bin/bash
# momwire#2237 risk 7, step 0: the keyed fill at coarse key bits (S7_BITS,
# measure-only) on decks printed as EZNEC prints (g7), to 6 decimals (d6) and
# at full precision (d17), against the switch-off fill of the same deck.
# usage: step7_0.sh OUTDIR < plan   (plan lines: KIND N DIGITS RSOIL BITS...)
# BITS: off | 40 (the exact key) | any other integer (S7_BITS)
out=$1; mkdir -p $out
cd "$(dirname "$0")/../.."
while read -r kind N dig rs rest; do
  [ -z "$kind" ] && continue
  for b in $rest; do
    name=${kind}${N}_d${dig}_r${rs}_$b
    envs="OMP_NUM_THREADS=4"
    case $b in
      off) envs="$envs MOMWIRE_X_CROSS_TRIPLE_REUSE=0";;
      40) envs="$envs MOMWIRE_X_CROSS_TRIPLE_REUSE=1";;
      *) envs="$envs MOMWIRE_X_CROSS_TRIPLE_REUSE=1 S7_BITS=$b";;
    esac
    env $envs PYTHONPATH=$PWD/src .venv/bin/python scratch/2237-triple-memo/run.py \
      $kind $N --digits $dig --r-soil $rs --save $out/$name.npy --tag $name \
      >> $out/results.jsonl 2>> $out/err.log
  done
done
echo '{"tag": "DONE"}' >> $out/results.jsonl
