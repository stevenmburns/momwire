#!/bin/bash
# B14: nec42-bs2 exe, base vs head, avx2 and sse2, every deck in /tmp/decksb14.
# Printouts compared byte for byte; any differing line is printed (the NEC-4.2
# slot prints wall-clock readings, which are expected to differ).
OUT=~/b14-gate/nec42; mkdir -p $OUT
export OMP_NUM_THREADS=${T:-8} MOMWIRE_SOMM_CACHE=0
H=${HEAD:-head}
for v in avx2 sse2; do for b in base $H; do
  mkdir -p $OUT/$b-$v
  for d in /tmp/decksb14/*.nec; do
    W=$(mktemp -d /tmp/mwrt-XXXX); cp $d $W/
    (cd $W && ~/b14-exe/$b/bspline_nec42-$v/momwire-nec42-bs2-standalone $(basename $d) out.txt > /dev/null 2>&1; echo "$b-$v $(basename $d) rc=$?")
    cp $W/out.txt $OUT/$b-$v/$(basename $d .nec).out 2>/dev/null; rm -rf $W
  done
done; done
for v in avx2 sse2; do for f in $OUT/base-$v/*.out; do
  g=$OUT/$H-$v/$(basename $f)
  if cmp -s $f $g; then echo "$v $(basename $f) SAME"; else echo "$v $(basename $f) DIFF: $(diff $f $g | grep "^[<>]" | head -4 | tr "\n" "|")"; fi
done; done
echo NEC42GATE_DONE
