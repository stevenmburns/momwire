#!/bin/bash
# timing.sh (HCA3 D): medians of 3, load1 < 1 checked before EVERY run, fresh temp dirs.
# Lanes: T=8 avx2 and T=2 sse2. Atlas cold = refit (both families) + the warm run, refit timed separately.
cd ~/mw-hca3/scratch/hca3
L=runs/timing.log; T3=$PWD/tables3; P=../../.venv/bin/python
waitq() { until [ $(awk "{print (\$1<1)}" /proc/loadavg) = 1 ]; do sleep 20; done; }
ld() { cut -d" " -f1 /proc/loadavg; }
n5() { # BIN DECK T TAG
  waitq; l0=$(ld); t=$(mktemp -d /tmp/n5XXXX); cp decks/$2.nec $t/d.nec
  ( cd $t && /usr/bin/time -f "%e %M" -o tm env OMP_NUM_THREADS=$3 OPENBLAS_NUM_THREADS=$3 $1 d.nec d.out > so 2>&1 )
  read w m < $t/tm; echo "$4 $2 T=$3 wall=$w rss_mb=$((m/1024)) load0=$l0 load1=$(ld)" >> $L; rm -rf $t; }
mw() { # EXE DECK T TAG CACHEDIR(or -) ENV...
  X=$1; D=$2; T=$3; TAG=$4; CD=$5; shift 5; waitq; l0=$(ld)
  if [ "$CD" = "-" ]; then C=$(mktemp -d /tmp/hca3t-XXXX); CE="MOMWIRE_SOMM_CACHE=0 MOMWIRE_SOMM_CACHE_DIR=$C"; else C=; CE="MOMWIRE_SOMM_CACHE=1 MOMWIRE_SOMM_CACHE_DIR=$CD"; fi
  r=$(./one.sh decks/$D.nec $T runs/tm-$TAG-$D-$T env $CE MW_HCA_ZDUMP=1 "$@" $X)
  echo "$TAG $D T=$T $r load0=$l0" >> $L; [ -n "$C" ] && rm -rf $C; }
rf() { # FAM T VARIANT TAG
  waitq; l0=$(ld)
  r=$(MW_HCA3_SWITCH=${MW_HCA3_SWITCH:-2} MOMWIRE_FORCE_VARIANT=$3 OMP_NUM_THREADS=$2 OPENBLAS_NUM_THREADS=1 MW_HCA3_EVFIX=3 $P -W ignore build_atlas.py refit $1 rf 7 \
      $([ $1 = above ] && echo 1e-9 || echo 1e-8) tables3/rf-$1-c.bin.layout.json /tmp/hca3-refit-$1.bin 2>/dev/null | tail -1)
  echo "$4 $1 T=$2 $r load0=$l0 load1=$(ld)" >> $L; rm -f /tmp/hca3-refit-$1.bin /tmp/hca3-refit-$1.bin.layout.json; }
echo "START $(date)" >> $L
for sw in 1 2 4 16 1e9; do for r in 1 2 3; do MW_HCA3_SWITCH=$sw rf above 8 avx2 refit-sw$sw; done; done
for lane in "8 avx2 " "2 sse2 -sse2"; do
  set -- $lane; T=$1; V=$2; SFX=$3
  for r in 1 2 3; do rf above $T $V refit-$V; rf below $T $V refit-$V; done
  for D in rf16 rf32 sr32-gn2 rf64; do
    S=$PWD/exe-ship-rz$SFX/momwire-nec5-razor2p-standalone; [ -z "$SFX" ] && S=$PWD/bin/rz-ship
    SB=$PWD/exe-ship-bs2$SFX/momwire-nec5-bs2-standalone; [ -z "$SFX" ] && SB=$PWD/bin/bs2-ship
    W=$(mktemp -d /tmp/hca3w-XXXX); WB=$(mktemp -d /tmp/hca3w-XXXX)
    ./one.sh decks/$D.nec $T runs/prime-$D env MOMWIRE_SOMM_CACHE=1 MOMWIRE_SOMM_CACHE_DIR=$W MOMWIRE_X_CROSSING_CHEB=1 $S > /dev/null
    ./one.sh decks/$D.nec $T runs/prime-$D env MOMWIRE_SOMM_CACHE=1 MOMWIRE_SOMM_CACHE_DIR=$WB $SB > /dev/null
    A="MW_HCA3_EVFIX=3 MW_HCA_TAU=1e-4 MW_HCA2_ABOVE=$T3/rf-above-c.bin MW_HCA2_BELOW=$T3/rf-below-c.bin"
    mw $SB $D $T bs2ship-cc$V - MOMWIRE_X_CROSSING_CHEB=1                       # expected refusal (razor-only feature)
    mw $PWD/bin/bs2-v2$SFX $D $T bs2atlas-cc$V - $A MOMWIRE_X_CROSSING_CHEB=1   # expected refusal
    for r in 1 2 3; do
      n5 /tmp/n5bin/nec5cl-simd-d0c1383-static $D $T nec5simd
      mw $S $D $T rzship-cc$V - MOMWIRE_X_CROSSING_CHEB=1
      mw $S $D $T rzship-cc-warm$V $W MOMWIRE_X_CROSSING_CHEB=1
      mw $SB $D $T bs2ship$V -
      mw $SB $D $T bs2ship-warm$V $WB
      mw $PWD/bin/rz-v2$SFX $D $T rzatlas$V - $A MOMWIRE_X_CROSSING_CHEB=1
      mw $PWD/bin/bs2-v2$SFX $D $T bs2atlas$V - $A
      mw $PWD/bin/rz-v2$SFX $D $T rzatlas-nocc$V - $A
    done
    rm -rf $W $WB
  done
done
echo "TIMINGDONE $(date)" >> $L
