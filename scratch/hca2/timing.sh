#!/bin/bash
# timing.sh: medians of 3, load1 < 1 re-checked before every run, fresh temp dirs.
# Configs per PLAN.md section 1. Log: runs/timing.log (one line a run, load at start and end).
cd ~/mw-hca2/scratch/hca2
L=runs/timing.log
XS=$PWD/exe-ship-rz/momwire-nec5-razor2p-standalone
XH=$PWD/exe-rz/momwire-nec5-razor2p-standalone
TB=$PWD/tables
H="MOMWIRE_X_CROSSING_CHEB=1 MW_HCA2_ABOVE=$TB/table-rf-above-1e-09.bin MW_HCA2_BELOW=$TB/table-rf-below-1e-09.bin MW_HCA_TAU=1e-4"
waitq() { until [ $(awk "{print (\$1<1)}" /proc/loadavg) = 1 ]; do sleep 20; done; }
ld() { cut -d" " -f1 /proc/loadavg; }
n5() { # BIN DECK T TAG
  waitq; l0=$(ld); t=$(mktemp -d /tmp/n5XXXX); cp decks/$2.nec $t/d.nec
  ( cd $t && /usr/bin/time -f "%e %M" -o tm env OMP_NUM_THREADS=$3 OPENBLAS_NUM_THREADS=$3 $1 d.nec d.out > so 2>&1 )
  read w m < $t/tm; echo "$4 $2 T=$3 wall=$w rss_mb=$((m/1024)) load0=$l0 load1=$(ld)" >> $L; rm -rf $t; }
mw() { # EXE DECK T TAG CACHEDIR(or -) ENV...
  X=$1; D=$2; T=$3; TAG=$4; CD=$5; shift 5; waitq; l0=$(ld)
  if [ "$CD" = "-" ]; then C=$(mktemp -d /tmp/hca2t-XXXX); CE="MOMWIRE_SOMM_CACHE=0 MOMWIRE_SOMM_CACHE_DIR=$C"; else C=; CE="MOMWIRE_SOMM_CACHE=1 MOMWIRE_SOMM_CACHE_DIR=$CD"; fi
  r=$(./one.sh decks/$D.nec $T runs/tm-$TAG-$D-$T env $CE MW_HCA_ZDUMP=1 "$@" $X)
  echo "$TAG $D T=$T $r load0=$l0" >> $L; [ -n "$C" ] && rm -rf $C; }
echo "START $(date)" >> $L
for D in rf32 rf64; do
  W=$(mktemp -d /tmp/hca2w-XXXX)   # shipcc warm: primed once, untimed
  ./one.sh decks/$D.nec 8 runs/prime-$D env MOMWIRE_SOMM_CACHE=1 MOMWIRE_SOMM_CACHE_DIR=$W MOMWIRE_X_CROSSING_CHEB=1 $XS > /dev/null
  for T in 1 2 8; do for r in 1 2 3; do
    n5 /tmp/n5bin/nec5cl-simd-d0c1383-static $D $T nec5simd
    [ $T = 1 ] && n5 /tmp/n5bin/nec5cl-x13-static $D $T nec5x13
    mw $XH $D $T hca2 - $H
    mw $XS $D $T shipcc - MOMWIRE_X_CROSSING_CHEB=1
    mw $XS $D $T shipcc-warm $W MOMWIRE_X_CROSSING_CHEB=1
    mw $XS $D $T ship -
  done; done
  rm -rf $W
done
echo "TIMINGDONE $(date)" >> $L
