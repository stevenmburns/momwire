#!/bin/bash
# momwire#2237 risk 7, step 0: the coarse key's drift split into the key
# alone and the route flips, as step 6's gate 2 split the exact key's:
# nosheet = switch off, no sheets; k<B> = keyed at 2^-B, no sheets, far
# blocks routed on EXACT rho (`_KEYED_ROUTE=0`); r<B> = keyed at 2^-B, no
# sheets, routed on keyed rho (as shipped, less the sheets a keyed fill skips).
# usage: step7_0dec.sh OUTDIR < plan   (plan lines: KIND N DIGITS RSOIL MODE...)
out=$1; mkdir -p $out
cd "$(dirname "$0")/../.."
while read -r kind N dig rs rest; do
  [ -z "$kind" ] && continue
  for m in $rest; do
    name=${kind}${N}_d${dig}_r${rs}_$m
    envs="OMP_NUM_THREADS=4 MOMWIRE_NEAR_INTERFACE_SHEET=0"
    case $m in
      nosheet) envs="$envs MOMWIRE_X_CROSS_TRIPLE_REUSE=0";;
      k*) envs="$envs MOMWIRE_X_CROSS_TRIPLE_REUSE=1 S7_BITS=${m#k} S6_KNOBS=_KEYED_ROUTE=0";;
      r*) envs="$envs MOMWIRE_X_CROSS_TRIPLE_REUSE=1 S7_BITS=${m#r}";;
    esac
    env $envs PYTHONPATH=$PWD/src .venv/bin/python scratch/2237-triple-memo/run.py \
      $kind $N --digits $dig --r-soil $rs --save $out/$name.npy --tag $name \
      >> $out/results.jsonl 2>> $out/err.log
  done
done
echo '{"tag": "DONE"}' >> $out/results.jsonl
