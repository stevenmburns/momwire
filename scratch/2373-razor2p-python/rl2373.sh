#!/bin/bash
# momwire#2373: paired, interleaved razor2p Python-route timing on Rocketlake.
# Run under `flock -x ~/timing.lock`. Every answer gets a fresh, empty
# MOMWIRE_SOMM_CACHE_DIR (as the issue's harness did); "warm" seeds only the
# accelerator digest sidecar into it, so the run skips hashing the binary and
# nothing else changes.
# usage: rl2373.sh OUT REPS BASIS "T..." DECK...
out=$1; reps=$2; basis=$3; Ts=$4; shift 4
declare -A PY=(
  [W105]=$HOME/mw-2373-pypi01050/bin/python
  [W106]=$HOME/mw-2373-pypi01060/bin/python
  [S105]=$HOME/mw-2373-base/.venv/bin/python
  [S106]=$HOME/mw-2373-v106/.venv/bin/python
)
BUILDS=${BUILDS:-"W105 W106 S105 S106 S105w S106w"}
SEED=$HOME/seed2373
quiet() { while [ "$(awk '{print ($1<0.5)}' /proc/loadavg)" != 1 ]; do sleep 10; done; }
mkdir -p $SEED
for b in S105 S106; do
  [ -f $SEED/$b/.binary-digests.json ] && continue
  mkdir -p $SEED/$b
  MOMWIRE_SOMM_CACHE_DIR=$SEED/$b ${PY[$b]} -I -c "from momwire import _somm_disk_cache as c; c.code_fingerprint()"
done
for p in $(seq $reps); do for d in "$@"; do for T in $Ts; do for b in $BUILDS; do
  k=${b%w}; P=${PY[$k]}
  quiet
  t=$(mktemp -d /tmp/r2373XXXX)
  [ "$b" != "$k" ] && cp $SEED/$k/.binary-digests.json $t/
  la=$(cut -d' ' -f1 /proc/loadavg)
  r=$(cd $t && env MOMWIRE_THREADS=$T OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MOMWIRE_SOMM_CACHE_DIR=$t $P -I $HOME/t2373.py $d $basis 2>/dev/null)
  echo "$(basename $d)|$basis|$b|T=$T|rep$p|$r|load=$la" >> $out
  rm -rf $t
done; done; done; done
echo DONE >> $out
