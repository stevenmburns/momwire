#!/bin/bash
# tq.sh LABEL SPECFILE : quiet-box queue; spec deck:cfg:threads.
cd "$(dirname "$0")"
while read -r spec; do
  [ -z "$spec" ] && continue
  IFS=: read -r d c th <<< "$spec"
  until flock -x ~/timing.lock ./one.sh "$1" "$d" "$c" "$th" < /dev/null; [ $? -ne 3 ]; do sleep 20; done
done < "$2"
echo "$(date -Is) DONE" >> "t_$1.jsonl.log"
