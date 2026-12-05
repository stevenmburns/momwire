#!/bin/bash
# stages_exe.sh EXE DECK STEPS: the instrumented exe's tensor-route stages
# (ms per frequency, mean over the steps after the first) reuse off and on.
# The instrumented exe is a local build with stage timers; its patch is
# instr_patch.py (never committed).
EXE=$1 DECK=$2 STEPS=$3
T=$(mktemp -d /tmp/mwrt-XXXX)
sed "s/^FR 0 [0-9]* /FR 0 $STEPS /" "$DECK" > $T/d.nec
for r in 0 1; do
  MOMWIRE_PORTAL_RUNTIME_DIR=$T MOMWIRE_X_PAIR_REUSE=$r "$EXE" $T/d.nec $T/o.txt 2> $T/e.txt
  echo "  reuse=$r $(sed -n 3p $T/o.txt | sed 's/^ *//')"
  awk '/^MW2249/{n[$2]++; if (n[$2] > 1) {s[$2]+=$3; m[$2]++}} END{for (k in s) printf "    %-20s %8.3f\n", k, s[k]/m[k]}' $T/e.txt | sort
done
rm -rf $T
