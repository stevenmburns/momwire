#!/bin/bash
# usage: matrix.sh SRC OUTDIR MODE...   MODE in default nosheet dense on on_nosheet
src=$1; out=$2; shift 2
mkdir -p $out
cd $src; export PYTHONPATH=$PWD/src
while read -r kind N rest; do
  name=${kind}${N}$(echo "$rest" | tr -d " -" | sed "s/digits/_d/;s/rsoil/_r/")
  for mode in "$@"; do
    envs="OMP_NUM_THREADS=4"
    case $mode in
      default) ;;
      nosheet) envs="$envs MOMWIRE_NEAR_INTERFACE_SHEET=0";;
      dense) envs="$envs MOMWIRE_CROSSING_FORCE_DENSE=1";;
      on) envs="$envs MOMWIRE_X_CROSS_TRIPLE_REUSE=1";;
      on_nosheet) envs="$envs MOMWIRE_X_CROSS_TRIPLE_REUSE=1 MOMWIRE_NEAR_INTERFACE_SHEET=0";;
      off0) envs="$envs MOMWIRE_X_CROSS_TRIPLE_REUSE=0";;
      on_route0) envs="$envs MOMWIRE_X_CROSS_TRIPLE_REUSE=1 MOMWIRE_NEAR_INTERFACE_SHEET=0 S6_KNOBS=_KEYED_ROUTE=0";;
      on_sheets) envs="$envs MOMWIRE_X_CROSS_TRIPLE_REUSE=1 S6_KNOBS=_KEYED_SHEETS=1";;
    esac
    env $envs .venv/bin/python scratch/2237-triple-memo/run.py $kind $N $rest --save $out/${name}_$mode.npy --tag ${name}_$mode >> $out/results.jsonl 2>> $out/err.log
  done
done < ${DECKS:-$HOME/s6res/decks.txt}
echo DONE >> $out/results.jsonl
