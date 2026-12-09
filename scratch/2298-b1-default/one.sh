#!/bin/bash
# one.sh DECK THREADS OUTPREFIX [VAR=val...] CMD [args...] : fresh short temp dir
# per run (NEC-5 reuses a Sommerfeld file from cwd), /usr/bin/time wall/RSS/CPU,
# keeps the printout, stderr, stdout under OUTPREFIX.*
DECK=$1; TH=$2; PFX=$3; shift 3
t=$(mktemp -d /tmp/rzpXXXX); cp $DECK $t/y.nec
( cd $t && /usr/bin/time -f "%e %M %U %S" -o tm env OMP_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH MOMWIRE_THREADS=$TH "$@" y.nec y.out >so 2>se )
cp $t/y.out $PFX.out 2>/dev/null; cp $t/se $PFX.err; cp $t/so $PFX.so
read w m u s < $t/tm
z=$(grep -A6 "ANTENNA INPUT PARAMETERS" $t/y.out 2>/dev/null | grep -E "^ +[0-9]+ +[0-9]+ " | head -1 | awk "{print \$7, \$8}")
ft=$(grep -A2 "MATRIX TIMING" $t/y.out 2>/dev/null | grep FILL | tr -s " " | sed "s/^ //")
echo "$(basename $PFX) th=$TH wall=$w rss_mb=$((m/1024)) user=$u sys=$s load=$(cut -d" " -f1 /proc/loadavg) Z=$z | $ft"
rm -rf $t
