#!/bin/bash
# run.sh EXE DECK T TAG [VAR=val...] : one run, cold Sommerfeld cache, Z dump; appends to runs/acc.log
cd ~/mw-hca2/scratch/hca2
X=$1; D=$2; T=$3; TAG=$4; shift 4
C=$(mktemp -d /tmp/hca2c-XXXX)
L=$(./one.sh decks/$D.nec $T runs/$TAG-$D env MOMWIRE_SOMM_CACHE=0 MOMWIRE_SOMM_CACHE_DIR=$C MW_HCA_ZDUMP=1 MOMWIRE_TIMES=1 "$@" $X)
echo "$TAG $L" >> runs/acc.log
grep -h "^HCA2 \(above\|below\)\|^times:" runs/$TAG-$D.err | sed "s/^/   /" >> runs/acc.log
rm -rf $C
echo "$TAG $L"
