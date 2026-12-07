#!/bin/bash
# The Linux release artifact of the no-Python executables (momwire#1512,
# momwire#1517): run INSIDE the manylinux_2_28 image, the one the wheels are
# built in, so the floor is glibc 2.28 and the compiler is the wheels'.
#
#     docker run --rm -v "$PWD:/io" -w /io quay.io/pypa/manylinux_2_28_x86_64 \
#         standalone/build_release_linux.sh OPENBLAS_DIR OUT_DIR
#
# -> OUT_DIR/momwire-nec5-linux-x86_64.tar.gz, which unpacks to one
# directory holding four engines, each ONE fat program (momwire#2228) that
# carries the avx2 and the sse2 builds of the C++ core and picks one when it
# starts, by CPU (MW_EXE_VARIANT=fat, CMakeLists.txt):
#
#   momwire-nec5-razor2p-linux        razor2p
#   momwire-nec5-bs2-linux            bs2 (`momwire-nec5-bs2`)
#   momwire-nec42-sinusoidal-linux    PREVIEW (momwire#1607): the NEC-4.2
#                                     slot's `momwire-nec42-sinusoidal`
#   momwire-nec42-linux               PREVIEW (momwire#1607 Phase C): the
#                                     NEC-4.2 slot's default `momwire-nec42`
#                                     (bs2)
#   <each>-avx2, <each>-sse2          the names up to 0.101.1, where each was
#                                     a one-variant build beside a picking
#                                     script: now hard links to the fat
#                                     program, which runs the variant its
#                                     name names (exe_name.h) and says so on
#                                     line 2; for one deprecation window
#   README.txt
#
# Each program is `momwire-nec5-razor2p-standalone` / `momwire-nec5-bs2-standalone` /
# `momwire-nec42-sinusoidal-standalone` / `momwire-nec42-bs2-standalone`
# (MW_EXE_NO_PYTHON), renamed: `nec5`
# in the name is what makes SimNEC write it NEC-5 decks (momwire#1239), and
# `nec42` NEC-4.2 decks (momwire#1443). OpenBLAS, libstdc++, libgcc and (where the
# toolchain has an archive of it) libgomp are linked in; glibc stays shared,
# at the 2.28 floor, as the wheels have it. Each fat link is held to
# scripts/linux_fat/check_link.py before it is staged (no start-up entry and
# no shared symbol in the avx2 copy, no AVX instruction in the sse2 one).
#
# MW_LINUX_BUILD=reference builds, instead, the one-variant avx2 and sse2
# builds of the same four engines, from the same image and sources, as
# OUT_DIR/momwire-nec5-linux-x86_64-reference.tar.gz: the reference the fat
# gates compare with (standalone.yml `linux-fat`), never released.
set -euo pipefail
OB=$(realpath -m "${1:?usage: build_release_linux.sh OPENBLAS_DIR OUT_DIR}")
OUT=$(realpath -m "${2:?usage: build_release_linux.sh OPENBLAS_DIR OUT_DIR}")
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODE=${MW_LINUX_BUILD:-fat}
case "$MODE" in
fat) PKG=momwire-nec5-linux-x86_64 ;;
reference) PKG=momwire-nec5-linux-x86_64-reference ;;
*)
    echo "MW_LINUX_BUILD must be fat or reference, not $MODE" >&2
    exit 2
    ;;
esac

# cmake, ninja and the fat build's Python (fat_elf_avx2.py, check_link.py)
# from the image's CPython 3.12, ahead of the image's own python3
if [ -x /opt/python/cp312-cp312/bin/python ]; then
    PY=/opt/python/cp312-cp312/bin/python
    command -v cmake > /dev/null && command -v ninja > /dev/null || "$PY" -m pip install -q cmake ninja
    export PATH="$(dirname "$PY"):$PATH"
fi
PY=$(command -v python3 || command -v python)

[ -f "$OB/libmwxp.a" ] && [ -f "$OB/libmwnp.a" ] || "$ROOT/standalone/build_openblas.sh" "$OB"

GOMP=$(gcc -print-file-name=libgomp.a)
STATIC_GOMP=OFF
[ -f "$GOMP" ] && STATIC_GOMP=ON

STAGE=$(mktemp -d)/$PKG
mkdir -p "$STAGE" "$OUT"

# What a program needs from the system, and the newest glibc symbol it asks
# for; MW_GLIBC_FLOOR (the workflow's 2.28) fails the build above it.
floor() {
    echo "== $1 (static libgomp: $STATIC_GOMP)"
    ldd "$1"
    newest=$(objdump -T "$1" | grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' | sort -uV | tail -1)
    echo "newest glibc symbol: $newest"
    if [ -n "${MW_GLIBC_FLOOR:-}" ] &&
        [ "$(printf '%s\n%s\n' "$newest" "$MW_GLIBC_FLOOR" | sort -V | tail -1)" != "$MW_GLIBC_FLOOR" ]; then
        echo "$1 asks for glibc $newest, above the $MW_GLIBC_FLOOR floor" >&2
        exit 1
    fi
}

build() {  # build BASIS VARIANT -> the build directory
    local B
    B=$(mktemp -d)
    cmake -S "$ROOT/standalone" -B "$B" -G Ninja -DMW_EXE_NO_PYTHON=ON \
        -DMW_EXE_BASIS=$1 -DMW_EXE_VARIANT=$2 -DMW_OPENBLAS_LIB="$OB/libmwxp.a" -DMW_OPENBLAS_NUMPY_LIB="$OB/libmwnp.a" \
        -DMW_EXE_STATIC_GOMP=$STATIC_GOMP -DPython3_EXECUTABLE="$PY" >&2
    cmake --build "$B" >&2
    echo "$B"
}

# engine: command name, CMake basis, the target it builds
for engine in "momwire-nec5-razor2p-linux razor2p momwire-nec5-razor2p-standalone" \
              "momwire-nec5-bs2-linux bspline_nec5 momwire-nec5-bs2-standalone" \
              "momwire-nec42-sinusoidal-linux sin42 momwire-nec42-sinusoidal-standalone" \
              "momwire-nec42-linux bspline_nec42 momwire-nec42-bs2-standalone"; do
    set -- $engine
    cmd=$1 basis=$2 target=$3
    if [ "$MODE" = reference ]; then
        for v in avx2 sse2; do
            B=$(build $basis $v)
            cp "$B/$target" "$STAGE/$cmd-$v"
            strip "$STAGE/$cmd-$v"
            chmod 755 "$STAGE/$cmd-$v"
            floor "$STAGE/$cmd-$v"
            rm -rf "$B"
        done
        continue
    fi
    B=$(build $basis fat)
    # the link, before anything is staged (scripts/linux_fat/check_link.py)
    "$PY" "$ROOT/scripts/linux_fat/check_link.py" "$B/$target" "$B/$target.map" "$B"
    cp "$B/$target" "$STAGE/$cmd"
    strip "$STAGE/$cmd"
    chmod 755 "$STAGE/$cmd"
    # the deprecated names: the same file (tar stores a hard link once)
    for v in avx2 sse2; do
        ln "$STAGE/$cmd" "$STAGE/$cmd-$v"
    done
    floor "$STAGE/$cmd"
    rm -rf "$B"
done
[ "$MODE" = fat ] && cp "$ROOT/standalone/release/README.txt" "$STAGE/README.txt"

# sorted, so each program precedes the hard links to it
tar -C "$(dirname "$STAGE")" --sort=name --owner=0 --group=0 -czf "$OUT/$PKG.tar.gz" "$PKG"
echo "$OUT/$PKG.tar.gz"
