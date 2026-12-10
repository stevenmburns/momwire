#!/bin/bash
# run3.sh EXE DECK T TAG [VAR=val...] : one run, cold Sommerfeld cache, Zin dump; appends to runs/acc.log
cd ~/mw-hca3/scratch/hca3
X=$1; D=$2; T=$3; TAG=$4; shift 4
mkdir -p runs
C=$(mktemp -d /tmp/hca3c-XXXX)
L=$(./one.sh decks/$D.nec $T runs/$TAG-$D env MOMWIRE_SOMM_CACHE=0 MOMWIRE_SOMM_CACHE_DIR=$C MW_HCA_ZDUMP=1 MOMWIRE_TIMES=1 "$@" $X)
echo "$TAG $L" >> runs/acc.log
grep -h "^HCA2 \(above\|below\)\|^HCA3\|^times:" runs/$TAG-$D.err | sed "s/^/   /" >> runs/acc.log
rm -rf $C
echo "$TAG $L"
