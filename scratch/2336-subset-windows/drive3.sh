#!/bin/bash
# drive3.sh : after drive.sh, c3 (c2 + per-unit tangent dots) installed,
# compared as bytes, timed.
cd "$(dirname "$0")"; T=$HOME/mw-2336/src/momwire; V=$HOME/mw-2336-var
until grep -q "DRIVE DONE" drive.log; do sleep 30; done
cp $V/c3/bspline.py $T/bspline.py; cp $V/c3/_schedule.py $T/_schedule.py
./cap.sh cmp /tmp/mw2336-ref c3_cmp.jsonl
./tq.sh c3 specs.txt
echo DRIVE3 DONE
