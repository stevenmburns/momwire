#!/bin/bash
# The fat Linux program's pick (momwire#2228), natively:
#
#     scripts/linux_fat/check_pick.sh DIR PROGRAM DECK
#
# DIR is the unpacked tarball, PROGRAM a command in it
# (momwire-nec5-razor2p-linux, ...), DECK one the engine serves. Checks, each
# printing what it saw:
#   - by CPU, the plain name runs avx2 where /proc/cpuinfo lists avx2 and fma,
#     sse2 elsewhere: the -version line and MW_EXE_TIMES's `simd` name it, and
#     line 2 of the printout carries it and no rename note;
#   - MOMWIRE_FORCE_VARIANT=sse2 runs sse2, with no avx2 initializer run;
#   - each old name (PROGRAM-avx2, PROGRAM-sse2, a hard link to the same
#     program) runs the variant it names, line 2 ending in its rename note in
#     one of the forms the 79-column rule leaves (`(renamed from ...)`);
#   - MOMWIRE_FORCE_VARIANT wins over the name.
# What each pick COMPUTES, against the one-variant builds, is
# scripts/windows_fat/fat_compare.py's (standalone.yml `linux-fat`).
set -euo pipefail
D=$1 P=$2 DECK=$3
fail=0
err() {
    echo "::error::$*"
    fail=1
}
flags=$(grep -m1 '^flags' /proc/cpuinfo)
cpu=sse2
case " $flags " in *" avx2 "*) case " $flags " in *" fma "*) cpu=avx2 ;; esac ;; esac
echo "this CPU: $cpu"
out=$(mktemp -d)

# name, MOMWIRE_FORCE_VARIANT, the variant it must run, a rename note?
while read -r name force want noted; do
    [ "$force" = - ] && force=
    if [ "$want" = avx2 ] && [ "$cpu" != avx2 ]; then
        echo "$name (MOMWIRE_FORCE_VARIANT=$force): skipped, this CPU runs no avx2"
        continue
    fi
    t=$(env ${force:+MOMWIRE_FORCE_VARIANT=$force} MW_EXE_TIMES=1 "$D/$name" -version 2>&1)
    echo "$name (MOMWIRE_FORCE_VARIANT=$force): $(echo "$t" | tr '\n' '|')"
    case "$t" in *"-standalone-$want "*) ;; *) err "$name: -version names no $want" ;; esac
    case "$t" in *"simd $want"*) ;; *) err "$name: ran no $want" ;; esac
    if [ "$want" = sse2 ]; then
        case "$t" in *"avx2 initializers"*) err "$name: ran the avx2 initializers on sse2" ;; esac
    fi
    env ${force:+MOMWIRE_FORCE_VARIANT=$force} "$D/$name" "$DECK" "$out/p.out"
    line2=$(sed -n 2p "$out/p.out" | tr -d '\r')  # the printout's CRLF
    echo "  line 2: $line2"
    if grep -q "NEC ERROR" "$out/p.out"; then err "$name: NEC ERROR"; fi
    case "$line2" in " momwire "*" $want"*) ;; *) err "$name: line 2 names no $want" ;; esac
    if [ "$noted" = yes ]; then
        case "$line2" in *" (renamed from "*")" | *" (renamed)") ;; *) err "$name: line 2 lacks the rename note" ;; esac
    else
        case "$line2" in *renamed*) err "$name: line 2 carries a rename note" ;; esac
    fi
done << EOF
$P - $cpu no
$P sse2 sse2 no
$P-avx2 - avx2 yes
$P-sse2 - sse2 yes
$P-sse2 avx2 avx2 yes
$P-avx2 sse2 sse2 yes
EOF
rm -rf "$out"
exit $fail
