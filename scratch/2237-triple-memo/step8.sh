#!/bin/bash
# momwire#2237 step 8: `snap_congruent` on printed decks. Modes:
#   off        both switches off
#   reuse      cross_triple_reuse on
#   snap       snap_congruent on
#   snapreuse  both on
#   noang      both on, the snap's angles each member's own (_SNAP_ANGLES=0)
#   ref        both on, the snap's profile sector 0's (_SNAP_PROFILE=reference)
#   nomirror   both on, the rotation mean only (_SNAP_MIRROR=0)
# usage: step8.sh OUTDIR [SAVE] < plan
#   plan lines: KIND N DIGITS RSOIL PHASE MODE...   (PHASE in degrees)
out=$1; save=$2; mkdir -p $out
cd "$(dirname "$0")/../.."
while read -r kind N dig rs ph rest; do
  [ -z "$kind" ] && continue
  for m in $rest; do
    name=${kind}${N}_d${dig}_r${rs}_p${ph}_$m
    envs="OMP_NUM_THREADS=4"
    case $m in
      off) ;;
      reuse) envs="$envs MOMWIRE_X_CROSS_TRIPLE_REUSE=1";;
      snap) envs="$envs MOMWIRE_X_SNAP_CONGRUENT=1";;
      snapreuse) envs="$envs MOMWIRE_X_CROSS_TRIPLE_REUSE=1 MOMWIRE_X_SNAP_CONGRUENT=1";;
      noang) envs="$envs MOMWIRE_X_CROSS_TRIPLE_REUSE=1 MOMWIRE_X_SNAP_CONGRUENT=1 S8_KNOBS=_SNAP_ANGLES=0";;
      ref) envs="$envs MOMWIRE_X_CROSS_TRIPLE_REUSE=1 MOMWIRE_X_SNAP_CONGRUENT=1 S8_KNOBS=_SNAP_PROFILE=reference";;
      nomirror) envs="$envs MOMWIRE_X_CROSS_TRIPLE_REUSE=1 MOMWIRE_X_SNAP_CONGRUENT=1 S8_KNOBS=_SNAP_MIRROR=0";;
    esac
    sv=""; [ -n "$save" ] && sv="--save $out/$name.npy"
    env $envs PYTHONPATH=$PWD/src .venv/bin/python scratch/2237-triple-memo/run.py \
      $kind $N --digits $dig --r-soil $rs --phase $ph $sv --tag $name \
      >> $out/results.jsonl 2>> $out/err.log
  done
done
echo '{"tag": "DONE"}' >> $out/results.jsonl
