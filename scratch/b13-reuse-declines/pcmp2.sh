#!/bin/bash
# pcmp2.sh A B: pcmp.sh with blank lines and the version line also dropped
# (the launcher prints leading blank lines the executable writes elsewhere,
# and this venv's dist metadata names an older version than its sources).
mask() { sed -E -e "s/FILL[:=].*//" -e "s/Radiation Compute Time.*//" -e "s/RUN TIME =.*//" -e "s/momwire [0-9.]+ sinusoidal/momwire V sinusoidal/" "$1" | grep -v "^[[:space:]]*$"; }
if cmp -s <(mask "$1") <(mask "$2"); then echo "IDENTICAL $1 $2"; else echo "DIFFER $1 $2"; diff <(mask "$1") <(mask "$2") | head -6; fi
