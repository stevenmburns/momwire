#!/bin/bash
# pcmp.sh A B [--body]: compare two printouts with their timing lines masked
# (FILL / FACTOR, Radiation Compute Time, RUN TIME); --body also drops lines
# 2-3, the header that says which features were tried and served.
mask() { sed -E -e "s/FILL[:=].*//" -e "s/Radiation Compute Time.*//" -e "s/RUN TIME =.*//" "$1" | if [ "$2" = "--body" ]; then sed "2,3d"; else cat; fi; }
if cmp -s <(mask "$1" "$3") <(mask "$2" "$3"); then echo "IDENTICAL $1 $2"; else echo "DIFFER $1 $2"; diff <(mask "$1" "$3") <(mask "$2" "$3") | head -6; fi
