#!/bin/bash
# timing.sh (HCA3 lane D, after the rebase onto momwire 502d85f8): medians of 3,
# load1 < 1 checked before EVERY run (waitq), fresh short temp dirs (one.sh).
# Lanes: T=8 avx2 and T=2 sse2 (sse2 exes built VARIANT=sse2; the Python
# refit under MOMWIRE_FORCE_VARIANT=sse2).
# Every exe configuration runs COLD (fresh MOMWIRE_SOMM_CACHE_DIR, store on)
# then WARM (a second run on that same store). The atlas tables are read from
# tables3/; the atlas BUILD is timed separately (refit, NTEST=0: nodes only,
# no validation points), per (family, soil) -- cold atlas = refit + cold run.
# Configurations (PLAN.md section 2):
#   rzship / rzship-cc / bs2ship / bs2ship-cc   shipped exes (git archive 502d85f8)
#   rzatlas-cc / rzatlas / bs2atlas-cc / bs2atlas   study exes, atlas on
#   nec5simd   NEC-5 SIMD, fresh cwd per run (it reuses SOMMPD.NEX from cwd)
cd ~/mw-hca3/scratch/hca3
L=runs/timingD.log; T3=$PWD/tables3; P=../../.venv/bin/python
waitq() { until [ $(awk "{print (\$1<1)}" /proc/loadavg) = 1 ]; do sleep 15; done; }
ld() { cut -d" " -f1 /proc/loadavg; }
n5() { # BIN DECK T TAG
  waitq; l0=$(ld); t=$(mktemp -d /tmp/n5XXXX); cp decks/$2.nec $t/d.nec
  ( cd $t && /usr/bin/time -f "%e %M" -o tm env OMP_NUM_THREADS=$3 OPENBLAS_NUM_THREADS=$3 $1 d.nec d.out > so 2>&1 )
  read w m < $t/tm
  z=$(grep -A4 "ANTENNA INPUT PARAMETERS" $t/d.out 2>/dev/null | tail -1 | awk "{print \$9, \$10}")
  echo "$4 $2 T=$3 cold wall=$w rss_mb=$((m/1024)) Z=$z load0=$l0" >> $L; rm -rf $t; }
pair() { # EXE DECK T TAG ENV... : cold (fresh store) then warm (same store)
  X=$1; D=$2; T=$3; TAG=$4; shift 4; C=$(mktemp -d /tmp/hca3t-XXXX)
  for st in cold warm; do
    waitq; l0=$(ld)
    r=$(./one.sh decks/$D.nec $T runs/tD-$TAG-$st-$D-$T env MOMWIRE_SOMM_CACHE=1 MOMWIRE_SOMM_CACHE_DIR=$C MW_HCA_ZDUMP=1 "$@" $X)
    echo "$TAG $D T=$T $st $r load0=$l0" >> $L
  done
  rm -rf $C; }
rf() { # FAM SOIL T VARIANT TAG : cold atlas build of one family, one soil, 7 MHz
  waitq; l0=$(ld)
  r=$(MW_HCA3_SWITCH=${MW_HCA3_SWITCH:-2} MOMWIRE_FORCE_VARIANT=$4 OMP_NUM_THREADS=$3 OPENBLAS_NUM_THREADS=1 MW_HCA3_EVFIX=3 $P -W ignore build_atlas.py refit $1 $2 7 \
      $([ $1 = above ] && echo 1e-9 || echo 1e-8) tables3/$2-$1-c.bin.layout.json /tmp/hca3-refit-$1-$2.bin 0 2>runs/rf-$5-$1-$2.err | tail -1)
  echo "$5 $1 $2 T=$3 $r load0=$l0 load1=$(ld)" >> $L; rm -f /tmp/hca3-refit-$1-$2.bin /tmp/hca3-refit-$1-$2.bin.layout.json; }
echo "START $(date) momwire $(git rev-parse --short HEAD)" >> $L
for sw in 1 2 4 16 1e9; do for r in 1 2 3; do MW_HCA3_SWITCH=$sw rf above rf 8 avx2 refit-sw$sw; done; done
for lane in "8 avx2 " "2 sse2 -sse2"; do
  set -- $lane; T=$1; V=$2; SFX=$3
  for r in 1 2 3; do for s in rf sea; do rf above $s $T $V refit-$V; rf below $s $T $V refit-$V; done; done
  RS=$PWD/bin/rz-ship$SFX; BS=$PWD/bin/bs2-ship$SFX; RA=$PWD/bin/rz-v2$SFX; BA=$PWD/bin/bs2-v2$SFX
  for D in rf16 rf32 sr32-gn2 sea16 rf64; do
    S=rf; [ $D = sea16 ] && S=sea
    A="MW_HCA3_EVFIX=3 MW_HCA_TAU=1e-4 MW_HCA2_ABOVE=$T3/$S-above-c.bin MW_HCA2_BELOW=$T3/$S-below-c.bin"
    if [ $D = sea16 ]; then   # shipped bs2 refuses sea16: record it once per lane, no reps
      pair $BS $D $T bs2ship$V MOMWIRE_X_CROSSING_CHEB=0
      pair $BS $D $T bs2ship-cc$V MOMWIRE_X_CROSSING_CHEB=1
    fi
    for r in 1 2 3; do
      n5 /tmp/n5bin/nec5cl-simd-d0c1383-static $D $T nec5simd$V
      pair $RS $D $T rzship$V MOMWIRE_X_CROSSING_CHEB=0
      pair $RS $D $T rzship-cc$V MOMWIRE_X_CROSSING_CHEB=1
      if [ $D != sea16 ]; then
        pair $BS $D $T bs2ship$V MOMWIRE_X_CROSSING_CHEB=0
        pair $BS $D $T bs2ship-cc$V MOMWIRE_X_CROSSING_CHEB=1
      fi
      pair $RA $D $T rzatlas-cc$V $A MOMWIRE_X_CROSSING_CHEB=1
      pair $RA $D $T rzatlas$V $A MOMWIRE_X_CROSSING_CHEB=0
      pair $BA $D $T bs2atlas-cc$V $A MOMWIRE_X_CROSSING_CHEB=1
      pair $BA $D $T bs2atlas$V $A MOMWIRE_X_CROSSING_CHEB=0
    done
  done
done
echo "TIMINGDONE $(date)" >> $L
