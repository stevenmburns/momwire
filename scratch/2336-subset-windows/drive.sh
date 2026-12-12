#!/bin/bash
# drive.sh : base timing, then c1 (lookup) and c2 (lookup + packed windows):
# each installed into the tree, its Z compared as bytes against the base
# capture, then timed.  Python-only variants: the build is unchanged.
cd "$(dirname "$0")"; T=$HOME/mw-2336/src/momwire; V=$HOME/mw-2336-var
./tq.sh base specs.txt
for v in c1 c2; do
  cp $V/$v/bspline.py $T/bspline.py; cp $V/$v/_schedule.py $T/_schedule.py
  ./cap.sh cmp /tmp/mw2336-ref ${v}_cmp.jsonl
  ./tq.sh $v specs.txt
done
echo DRIVE DONE
