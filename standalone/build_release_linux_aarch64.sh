#!/bin/bash
# The one-off Linux aarch64 no-Python executables (Steve, 2026-11-29: an
# artifact, not a release platform): run INSIDE the manylinux_2_28 aarch64
# image, the one the aarch64 wheels are built in (wheels.yml
# `build_wheels_linux_arm64`), so the floor is glibc 2.28 and the compiler is
# the wheels'.
#
#     docker run --rm -v "$PWD:/io" -w /io quay.io/pypa/manylinux_2_28_aarch64 \
#         standalone/build_release_linux_aarch64.sh OPENBLAS_DIR OUT_DIR
#
# -> OUT_DIR/momwire-nec5-linux-aarch64.tar.gz, which unpacks to one
# directory holding the two NEC-5 drop-ins:
#
#   momwire-nec5-razor2p-linux   razor2p (`momwire-nec5-razor2p`)
#   momwire-nec5-bs2-linux       bs2 (`momwire-nec5-bs2`)
#   README.txt
#
# ONE build per engine, where x86-64 has one fat program carrying two
# (build_release_linux.sh, momwire#2228): there is no AVX2 to pick on. Each is the
# `legacy` variant, what setup.py's non-x86 Linux branch builds (the x86
# flags minus -mavx2 -mfma, no libmvec) and the name `momwire._accel` loads
# it under, so the -version line and printout line 2 say
# `...-standalone-legacy`, as the macOS build's do. The command name is the
# build itself, not a script: SimNEC's engine path points straight at it.
#
# OpenBLAS (build_openblas.sh's aarch64 branch: the wheels' TARGET=ARMV8 and
# DYNAMIC_ARCH), libstdc++, libgcc and (where the toolchain has an archive of
# it) libgomp are linked in; glibc stays shared, at the 2.28 floor.
set -euo pipefail
OB=$(realpath -m "${1:?usage: build_release_linux_aarch64.sh OPENBLAS_DIR OUT_DIR}")
OUT=$(realpath -m "${2:?usage: build_release_linux_aarch64.sh OPENBLAS_DIR OUT_DIR}")
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PKG=momwire-nec5-linux-aarch64

case "$(uname -m)" in
    aarch64 | arm64) ;;
    *) echo "build_release_linux_aarch64.sh runs on aarch64 (this is $(uname -m))" >&2; exit 1 ;;
esac

# cmake and ninja from the image's CPython when the image has none
if ! command -v cmake > /dev/null || ! command -v ninja > /dev/null; then
    PY=/opt/python/cp312-cp312/bin/python
    "$PY" -m pip install -q cmake ninja
    export PATH="$(dirname "$PY"):$PATH"
fi

[ -f "$OB/libmwxp.a" ] && [ -f "$OB/libmwnp.a" ] || "$ROOT/standalone/build_openblas.sh" "$OB"

GOMP=$(gcc -print-file-name=libgomp.a)
STATIC_GOMP=OFF
[ -f "$GOMP" ] && STATIC_GOMP=ON

STAGE=$(mktemp -d)/$PKG
mkdir -p "$STAGE" "$OUT"
# engine: command name, CMake basis, the target it builds
for engine in "momwire-nec5-razor2p-linux razor2p momwire-nec5-razor2p-standalone" \
              "momwire-nec5-bs2-linux bspline_nec5 momwire-nec5-bs2-standalone"; do
    set -- $engine
    cmd=$1 basis=$2 target=$3
    B=$(mktemp -d)
    cmake -S "$ROOT/standalone" -B "$B" -G Ninja -DMW_EXE_NO_PYTHON=ON \
        -DMW_EXE_BASIS=$basis -DMW_EXE_VARIANT=legacy \
        -DMW_OPENBLAS_LIB="$OB/libmwxp.a" -DMW_OPENBLAS_NUMPY_LIB="$OB/libmwnp.a" \
        -DMW_EXE_STATIC_GOMP=$STATIC_GOMP
    cmake --build "$B"
    cp "$B/$target" "$STAGE/$cmd"
    strip "$STAGE/$cmd"
    chmod 755 "$STAGE/$cmd"

    # What the build needs from the system, and the newest glibc symbol it
    # asks for; MW_GLIBC_FLOOR (the workflow's 2.28) fails the build above it.
    echo "== $cmd (static libgomp: $STATIC_GOMP)"
    ldd "$STAGE/$cmd"
    if ldd "$STAGE/$cmd" | grep -q libmvec; then
        echo "$cmd needs libmvec, which glibc has on aarch64 only from 2.38" >&2
        exit 1
    fi
    newest=$(objdump -T "$STAGE/$cmd" | grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' | sort -uV | tail -1)
    echo "newest glibc symbol: $newest"
    if [ -n "${MW_GLIBC_FLOOR:-}" ] &&
        [ "$(printf '%s\n%s\n' "$newest" "$MW_GLIBC_FLOOR" | sort -V | tail -1)" != "$MW_GLIBC_FLOOR" ]; then
        echo "$cmd asks for glibc $newest, above the $MW_GLIBC_FLOOR floor" >&2
        exit 1
    fi
done
cp "$ROOT/standalone/release/README-linux-aarch64.txt" "$STAGE/README.txt"

tar -C "$(dirname "$STAGE")" --owner=0 --group=0 -czf "$OUT/$PKG.tar.gz" "$PKG"
echo "$OUT/$PKG.tar.gz"
