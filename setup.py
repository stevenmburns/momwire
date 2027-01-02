import glob
import os
import platform
import subprocess
import sys
import sysconfig
import warnings

from pybind11.setup_helpers import ParallelCompile, Pybind11Extension
from setuptools import setup
from pathlib import Path

from setuptools.command.build_ext import build_ext

# Build-time error classes. setuptools.errors is the modern home (distutils is
# removed in Python 3.12+); fall back to distutils for very old setuptools.
try:
    from setuptools.errors import CCompilerError, ExecError, FileError, PlatformError
except ImportError:  # pragma: no cover - ancient setuptools
    from distutils.errors import (  # type: ignore[no-redef]
        CCompilerError,
    )
    from distutils.errors import (
        DistutilsExecError as ExecError,
    )
    from distutils.errors import (
        DistutilsFileError as FileError,
    )
    from distutils.errors import (
        DistutilsPlatformError as PlatformError,
    )

# momwire._accelerators is an *optional* C++ speedup: every module that imports
# it (_bspline_kernels, bspline, hmatrix,
# sinusoidal) guards the import with `try/except ImportError` and falls back to
# a pure-Python/numpy path. So a platform with no working compiler / libmvec /
# libomp (musllinux, glibc < 2.28, an arch outside the wheel matrix, or no
# toolchain at all) should still get a usable install rather than a hard
# `pip install` failure. This cmdclass makes a failed extension build a warning
# instead of an error, leaving the package importable in pure-Python mode.
#
# This does NOT let a silently-degraded *wheel* ship: the cibuildwheel
# test-command asserts `import momwire._accelerators` succeeds, so any CI wheel
# that fails to compile the extension fails its tests. The graceful path is only
# for source (sdist) installs on unsupported platforms.
_OPTIONAL_BUILD_ERRORS = (
    CCompilerError,
    ExecError,
    PlatformError,
    FileError,  # inplace copy of an extension that never got built
    FileNotFoundError,  # compiler binary absent
)


class OptionalBuildExt(build_ext):
    def run(self):
        try:
            super().run()
        except _OPTIONAL_BUILD_ERRORS as exc:
            self._warn(exc)

    def build_extension(self, ext):
        # PER-EXTENSION OBJECT TREE (momwire#1032). distutils names an object
        # file after its SOURCE path, not after the extension being built, so
        # two extensions compiled from the SAME sources with DIFFERENT flags
        # collide in `build/temp.../src/momwire/*.o`: the second link reuses
        # the first's objects and produces a second .so with the first's code.
        # That failure is silent and total — the "baseline" extension would
        # contain AVX2 instructions and fault on exactly the CPUs the double
        # build exists for, while importing cleanly on every box we own.
        base_temp = self.build_temp
        self.build_temp = os.path.join(base_temp, ext.name.rsplit(".", 1)[-1])
        try:
            super().build_extension(ext)
        except _OPTIONAL_BUILD_ERRORS as exc:
            self._warn(exc)
            return
        finally:
            self.build_temp = base_temp
        if os.environ.get("MOMWIRE_STRIP_SYMBOLS") == "1":
            self._split_debug(Path(self.get_ext_fullpath(ext.name)))

    @staticmethod
    def _split_debug(so: Path) -> None:
        """Move the DWARF out of a built extension, KEEP the symbol table.

        The released Linux wheel shipped both extensions unstripped and the
        debug info was 38 MB of it — while the Windows wheel ships the same
        `_accelerators` at 1.8 MB, because MSVC puts debug info in a separate
        .pdb that is not distributed (momwire#1030).

        `--strip-debug` rather than `-s`, and the difference is worth the
        bytes. Measured on this extension:

            published (unstripped)   34.8 MB
            strip --strip-debug       2.2 MB   .symtab kept, 1998 symbols
            strip -s                  1.9 MB   no symbols at all

        0.4 MB across both extensions buys a segfault backtrace that NAMES our
        functions instead of printing addresses. The DWARF goes to a sibling
        `<name>.debug` linked by build ID, so a debugger given both still has
        everything the unstripped build had.

        `-g` in the compile flags stays either way: it pairs with
        `-fno-omit-frame-pointer` so a profile can walk the Python/C++
        boundary, and this runs after the link.
        """
        if not so.exists() or sys.platform not in ("linux", "linux2"):
            return
        dbg = so.with_suffix(so.suffix + ".debug")
        try:
            subprocess.run(
                ["objcopy", "--only-keep-debug", str(so), str(dbg)], check=True
            )
            subprocess.run(["strip", "--strip-debug", str(so)], check=True)
            # Run from the extension's own directory and name both files
            # RELATIVELY: `--add-gnu-debuglink` resolves its argument against
            # the cwd, and objcopy writes its temp file there too, so an
            # absolute target with a changed cwd fails on the temp file.
            subprocess.run(
                ["objcopy", f"--add-gnu-debuglink={dbg.name}", so.name],
                check=True,
                cwd=so.parent,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            # binutils absent or refusing: ship the unstripped extension
            # rather than fail the build. Bigger, never broken.
            print(f"momwire: could not split debug info from {so.name}: {exc}")
            return
        # MOVE the sidecar out of the package directory. `build_py` packages
        # everything under it, so leaving `<name>.so.debug` there put the DWARF
        # straight back into the wheel — measured, the first version of this
        # shipped both. `--add-gnu-debuglink` has already recorded the basename
        # and its CRC, so a debugger still finds the file through the standard
        # search path once it is installed alongside; the release artefact is
        # built from `build/debug/`.
        out = Path("build") / "debug"
        try:
            out.mkdir(parents=True, exist_ok=True)
            dbg.replace(out / dbg.name)
        except OSError as exc:
            dbg.unlink(missing_ok=True)
            print(f"momwire: dropped {dbg.name} (could not move it aside: {exc})")
            return
        print(f"momwire: {so.name} DWARF -> {out / dbg.name}, symbols kept")

    @staticmethod
    def _warn(exc):
        # The graceful path exists for sdist installs on unsupported
        # platforms. A DEVELOPMENT build wants the opposite: `make build`
        # sets MOMWIRE_REQUIRE_ACCEL=1 so a broken toolchain fails the lane
        # instead of exiting 0 and leaving a stale in-place .so — the
        # repo's documented measurement hazard (#716 review).
        if os.environ.get("MOMWIRE_REQUIRE_ACCEL") == "1":
            raise exc
        warnings.warn(
            f"a momwire C++ extension failed to build ({exc!r}); "
            "installing in pure-Python mode. The solver will work but run "
            "slower. Install a C++ toolchain (and on Linux, glibc>=2.28 with "
            "libmvec) for the accelerated path.",
            stacklevel=2,
        )


# The accelerator is built on all three platforms; the vectorization strategy
# differs per platform. Linux/GCC binds the inner sincos to glibc's libmvec
# (-lmvec) via the `omp declare simd` block in _accelerators.cpp; Windows/MSVC
# has no libmvec, so it relies on /arch:AVX2 autovectorization plus OpenMP
# parallelism; macOS Apple Silicon (arm64) has neither libmvec nor AVX2, so it
# relies on Homebrew libomp for OpenMP parallelism and lets clang autovectorize
# the inner loops for NEON. Linux on aarch64 takes the macOS arm64 port's
# flags under GCC (the note after the Linux branch). The .cpp guards the
# libmvec-specific declarations to x86 GCC, non-Apple. If the extension fails
# to build/import, the solvers fall back to pure Python.
#
# `platform.machine()` spellings for the x86 family, lowercased: what gets
# AVX2 flags and libmvec on Linux, and the double build below.
_X86_MACHINES = {"x86_64", "amd64", "x86", "i386", "i486", "i586", "i686"}

if sys.platform == "win32":
    # OpenMP on MSVC is a minefield for this code: /openmp:experimental rejects
    # unsigned loop indices (the kernels use size_t) and silently drops the
    # `reduction` clause from `omp simd` (a correctness hazard), while
    # /openmp:llvm rejects the `omp simd` directive outright. We use
    # /openmp:llvm — it supports the OpenMP 3.0 `collapse` clause and unsigned
    # loop indices, so the parallel-for loops need no changes — and the .cpp
    # neutralizes the `omp simd` directives under _MSC_VER, leaving /arch:AVX2
    # autovectorization to handle the inner loops. /arch:AVX2 matches the Linux
    # AVX2 baseline.
    # /MP: MSVC's own parallel compile across the accelerator's TUs. Needed because
    # pybind11's ParallelCompile below is a verified NO-OP here — it patches
    # the distutils base Compiler.compile, and MSVC's compiler class overrides
    # compile() in its own class dict, so the patch never runs. Without /MP
    # the split would make Windows wheel builds strictly SLOWER than the
    # monolith (one serial preamble parse per TU) — the #710 review's finding.
    #
    # /fp:fast is NOT the IEEE contract the GCC/clang branches below now keep
    # (momwire#1194). It licenses MSVC to contract a*b+c into an FMA and to
    # REASSOCIATE sums anywhere in the translation unit, so on Windows an edit
    # to one function can move another function's results at the ulp level,
    # and the order-fixing work of #781/#1193 holds only where the compiler
    # chooses to keep it. It stays for now because Windows speed cannot be
    # measured off Windows; moving to /fp:precise (plus /fp:contract, which
    # keeps contraction inside a single expression only) is the follow-up.
    # /std:c++17: every extension is C++17 (the near-interface pair already
    # was, momwire#680). MSVC's default is C++14.
    # /D_USE_MATH_DEFINES= (empty, the same text as the headers' own
    # #define): M_PI for every TU, including the Python-free cores, whose
    # first standard header can come before `_mw_core.h` (momwire#1512).
    extra_compile_args = [
        "/O2",
        "/arch:AVX2",
        "/openmp:llvm",
        "/fp:fast",
        "/MP",
        "/std:c++17",
        "/D_USE_MATH_DEFINES=",
    ]
    extra_link_args = []
elif sys.platform == "darwin":
    # Apple clang ships no OpenMP runtime and macOS has no libmvec, so this
    # branch is deliberately the "simple pragmas" port: Homebrew's libomp gives
    # us the OpenMP parallel-for + omp-simd directives (passed through Apple
    # clang via -Xpreprocessor -fopenmp), and clang autovectorizes the inner
    # sincos for NEON on its own. No -mavx2/-mfma (arm64 has no AVX2) and no
    # -lmvec (no vectorized libm on macOS); the libmvec `declare simd` block in
    # _accelerators.cpp is #ifdef'd off under __APPLE__. delocate vendors the
    # libomp dylib into the wheel (the -rpath below points the extension at it).
    #
    # std::filesystem (the Python-free cores' Sommerfeld grid stores,
    # momwire#1512) is available from macOS 10.15; python.org's universal2
    # build targets 10.13, so an editable or sdist build there would fail to
    # compile the extension and fall back to pure Python. Raise the target to
    # 10.15 where it is lower; the wheels already build for 14.0
    # (pyproject.toml's cibuildwheel environment).
    _target = os.environ.get("MACOSX_DEPLOYMENT_TARGET") or str(
        sysconfig.get_config_var("MACOSX_DEPLOYMENT_TARGET") or ""
    )
    if tuple(int(p) for p in _target.split(".")[:2] if p.isdigit()) < (10, 15):
        os.environ["MACOSX_DEPLOYMENT_TARGET"] = "10.15"
    _libomp = os.environ.get("LIBOMP_PREFIX", "/opt/homebrew/opt/libomp")
    extra_compile_args = [
        "-O3",
        "-Xpreprocessor",
        "-fopenmp",
        # Same errno rationale as the Linux branch: let the vectorizer run.
        "-fno-math-errno",
        # No implicit FMA contraction: see the Linux branch (momwire#1194).
        "-ffp-contract=off",
        "-std=gnu++17",
        f"-I{os.path.join(_libomp, 'include')}",
    ]
    extra_link_args = [
        f"-L{os.path.join(_libomp, 'lib')}",
        "-lomp",
        f"-Wl,-rpath,{os.path.join(_libomp, 'lib')}",
    ]
else:
    extra_compile_args = [
        # Force -O3 -- Debian's Python CFLAGS inject -O2 before our flags
        # and pybind11's default -O3 doesn't override that. Our -O3 here
        # comes after both and wins (gcc takes the last -O).
        "-O3",
        "-fopenmp",
        "-fopenmp-simd",
        # AVX2 + FMA: required for the SIMD inner-loop sincos in
        # _accelerators.cpp to use libmvec (vectorized libm). KBL/HSW
        # and newer Intel; matches what pybind11 release wheels can't
        # assume but a local pip install -e . can.
        "-mavx2",
        "-mfma",
        # `std::cos` / `std::sin` set errno on domain errors by default,
        # which is a global side effect that blocks auto-vectorization.
        # We don't care about errno from a deterministic-domain real input,
        # so disable the side effect to let the vectorizer kick in.
        "-fno-math-errno",
        # No implicit FMA contraction (momwire#1194). In GNU dialect mode GCC
        # defaults to -ffp-contract=fast: any a*b+c MAY be fused into one FMA,
        # which rounds once instead of twice, and whether it is depends on
        # what the optimizer sees after inlining. GCC inlines against
        # translation-unit-wide budgets, so an edit to ONE function changed the
        # fused/unfused split in others: #1187's two-line change to
        # `pair_extents_below` moved hub_deck(16)'s Z by 7e-20 of max|Z|
        # through the below/transmitted grid-fill integrands it never touched.
        # With contraction off, every a*b+c rounds twice exactly as written
        # and a fused op exists only where the source spells one
        # (`_fma_inline.h`). An edit can still change how GCC inlines other
        # functions, but no longer what they compute: rerunning #1187's edit
        # with this flag changed the same functions' code and left every Z
        # bit-identical. (Not covered: an edit that flips whether a loop is
        # vectorized onto libmvec, whose sin/cos differ from scalar libm in
        # the last bits.)
        "-ffp-contract=off",
        "-g",
        "-fno-omit-frame-pointer",
        "-std=gnu++17",
    ]
    extra_link_args = ["-fopenmp", "-lpthread", "-lmvec"]
    # Linux on a non-x86 CPU (aarch64): the darwin branch's "simple pragmas"
    # set, under GCC. `-mavx2 -mfma` name x86 instructions, which aarch64 GCC
    # rejects outright. `-lmvec` has nothing to bind and nothing to find: the
    # `omp declare simd` blocks are x86-only (`_mw_core.h` says why), and
    # glibc's AArch64 libmvec arrived only in 2.38, so the manylinux_2_28 image
    # (glibc 2.28) the aarch64 wheels build in ships no libmvec.so and the link
    # would fail on the missing library. What is left is OpenMP,
    # -fno-math-errno and -ffp-contract=off, with GCC's own NEON
    # autovectorization through scalar libm. -ffp-contract=off matters MORE
    # here than on x86: FMA is in the aarch64 base ISA, so GCC's default
    # contraction would fuse a*b+c wherever it liked.
    #
    # A filter of the x86 lists rather than lists of its own, so the x86 flags
    # above stay the one source and an x86 build is byte-identical.
    if platform.machine().lower() not in _X86_MACHINES:
        extra_compile_args = [
            a for a in extra_compile_args if a not in ("-mavx2", "-mfma")
        ]
        extra_link_args = [a for a in extra_link_args if a != "-lmvec"]

# The near-interface twin (momwire#680 U2) compiles against the vendored
# scipy/xsf headers (extern/xsf, header-only), which are C++17. It used to be
# the ONLY C++17 extension, with `_accelerators` held at gnu++11 so it stayed
# byte-untouched. `_accelerators` moved to C++17 too after a same-machine
# comparison over every exercised bound function found no moved output bit.
# The two lists are now the same flags.
_near_compile_args = list(extra_compile_args)

# The inline headers `_accelerators.cpp` pulls in. setuptools rebuilds an
# object file only when a listed source or DEPENDENCY is newer than it, and a
# header it has never been told about is neither: without this list, editing
# `_contour_engine_inline.h` and re-running `build_ext --inplace` prints
# "copying build/lib.../_accelerators...so" and silently re-installs the OLD
# binary. That is a measurement hazard, not just an inconvenience — momwire#568
# spent a benchmark round comparing a stale .so against numpy and read a 6x
# speedup where the current code had 19x. Every new inline header belongs here.
_ACCEL_HEADERS = [
    # momwire#1433: the exact ring kernel and its dedup table, shared by the
    # 1410 pair-moment TU and the 1433 point-moment TU.
    "src/momwire/_exact_kernel_ring_inline.h",
    "src/momwire/_exact_kernel_table_inline.h",
    # momwire#1438: the two-radius point moments, included by the 1433 TU.
    "src/momwire/_exact_kernel_cross_inline.h",
    # momwire#1615: the two-radius kernel those and bs2's Galerkin cross
    # moments share, and the cross moments (the 1410 TU and its core twin).
    "src/momwire/_exact_kernel_ring2_inline.h",
    "src/momwire/_exact_kernel_coaxial_cross_inline.h",
    # momwire#2291: the line key plan both cross rows classes read.
    "src/momwire/_exact_kernel_line_plan_inline.h",
    # The geometry-keyed plan store: the line plans, the reuse plans and the
    # razor2p and bs2 crossing serves' plans.
    "src/momwire/_plan_cache.h",
    "src/momwire/_bspline_static_moments_inline.h",
    "src/momwire/_bspline_ek_moments_inline.h",
    "src/momwire/_contour_engine_inline.h",
    "src/momwire/_somm_below_six_inline.h",
    # momwire#1718 S12: the transmitted family's integrand, node and pair
    # kernel, shared by `_accel_mw568.cpp` and `_somm_transmitted_core.cpp`.
    "src/momwire/_somm_transmitted_six_inline.h",
    # The shared preamble of the split TUs (momwire#687): includes, the OpenMP
    # simd declarations and the cancellation machinery. Every accelerator TU
    # includes it, so an edit here must rebuild all of them -- the momwire#568
    # stale-.so lesson, which is exactly why this list exists.
    "src/momwire/_accel_common.h",
    "src/momwire/_accel_somm_proj_inline.h",
    "src/momwire/_somm_field_core.h",
    "src/momwire/_branch_cut_inline.h",
    # The integrands' complex division without the libgcc call (momwire#1441),
    # included by `_contour_engine_inline.h`, `_accel_somm.cpp` and
    # `_accel_mw568.cpp`.
    "src/momwire/_cdiv_inline.h",
    # Both of these were MISSING until momwire#824, and the omission is what
    # that issue actually was. The far static-moment header is included by
    # _accel_bspline.cpp; the cross-lane stable spellings (#799) by three TUs.
    # An edit to either recompiled nothing, `build_ext --inplace` reported
    # success, and the OLD object was relinked and re-copied -- so the .so
    # stopped matching its own source while every test that reads the source
    # kept passing. #824 was read as a libm `pow` divergence for exactly this
    # reason: it is reproducible, box-local (CI always builds cold, so CI
    # cannot see it), and survives a `git checkout main`, because it is the
    # BINARY that is stale and not the tree. tests/test_accel_header_deps.py
    # now enforces the whole list against the sources' own #includes.
    "src/momwire/_bspline_static_far_inline.h",
    "src/momwire/_stable_inline.h",
    # The explicit fused multiply-adds (momwire#1194), included by
    # `_accel_common.h` (so every TU above) and `_contour_engine_inline.h`.
    "src/momwire/_fma_inline.h",
    # The interface-crossing sentences' shared tail (momwire#2057), included by
    # the razor and bspline front halves.
    "src/momwire/_crossing_refusal_text.h",
    # The crossing-node separation floor and its refusal (momwire#2314),
    # included by the razor, bspline and sinusoidal front halves.
    "src/momwire/_crossing_node_floor.h",
    # A buried wire's free end in the plane read into the soil (momwire#2222),
    # included by the razor, bspline and sinusoidal front halves.
    "src/momwire/_soil_ends_inline.h",
    # How a refusal names a wire, the deck tag or the index (momwire#2111),
    # included by the bspline and sinusoidal front halves.
    "src/momwire/_wire_names.h",
    # Design D4's vector bracket, included by `_accel_razor.cpp`.
    "src/momwire/_accel_razor_cplx.h",
    # The complex-k Galerkin far fill's vector sweep (momwire#1224), included
    # by `_accel_sinusoidal.cpp`.
    "src/momwire/_accel_sinusoidal_cplx.h",
    # The point-matched kernels' Python-free core and the series helpers it
    # shares with the Galerkin far fill (momwire#1607 B1).
    "src/momwire/_sinusoidal_core.h",
    # The Sinusoidal-Galerkin far fill's Python-free core (momwire#1718 S1).
    "src/momwire/_sinusoidal_galerkin_core.h",
    "src/momwire/_sinusoidal_nec4_core.h",
    # NEC-2's interaction approximation (`nec2_far_approx`).
    "src/momwire/_sinusoidal_far_core.h",
    "src/momwire/_sinusoidal_series_inline.h",
    # The SIMD lane layer (momwire#1372), included by the lane kernels'
    # TUs and `_accel_somm_proj_inline.h`.
    "src/momwire/_lanes.h",
    # The Sommerfeld integrands' lanes (momwire#1441 step 3): the lane
    # primitives, and the above-ground integrand on them (`_accel_somm.cpp`).
    "src/momwire/_somm_lanes_inline.h",
    "src/momwire/_somm_six_lanes_inline.h",
    # ... and the contour engine's tail integrand on them (`_accel_mw568.cpp`).
    "src/momwire/_contour_lanes_inline.h",
    # The field-form Galerkin assembly's compute half, shared by
    # `_accel_mw568.cpp`'s binding and bs2's buried fill (momwire#1517 step 4).
    "src/momwire/_field_galerkin_inline.h",
    # The core/binding split: the Python-free preamble, the numpy -> view
    # seam, and the razor core's interface.
    "src/momwire/_mw_core.h",
    # MOMWIRE_TIMES's stage tally: the grid cores, the LU
    # paths and the printout core count into it; `_accelerators.cpp` reads it.
    "src/momwire/_mw_times.h",
    # The printout's served notes (momwire#2186): the printout cores read
    # it, the fill cores record into it.
    "src/momwire/_served_note.h",
    # The point-gap advisory (momwire#2496), recorded by the two run halves for
    # the no-Python executables (momwire#2539).
    "src/momwire/_point_gap_core.h",
    # Python's repr of a float / str (the refusals' and argument errors' text).
    "src/momwire/_py_text.h",
    "src/momwire/_mw_binding.h",
    "src/momwire/_razor_core.h",
    "src/momwire/_razor_solve_core.h",
    "src/momwire/_pair_reuse_core.h",
    "src/momwire/_razor_pair_reuse_core.h",
    "src/momwire/_bspline_pair_reuse_core.h",
    "src/momwire/_bend_bs2_core.h",
    "src/momwire/_razor_front_core.h",
    "src/momwire/_razor_buried_core.h",
    "src/momwire/_somm_below_proj_core.h",
    "src/momwire/_somm_below_grid_core.h",
    "src/momwire/_somm_below_fill_core.h",
    "src/momwire/_somm_transmitted_core.h",
    # The below/below remainder's batch projection, shared by razor's buried
    # fill and bs2's (momwire#1517 step 4).
    "src/momwire/_somm_below_remainder_inline.h",
    "src/momwire/_near_interface_core.h",
    "src/momwire/_near_interface_eval.h",
    # `crossing_cheb`'s table, included into `_near_interface_eval.cpp`.
    "src/momwire/_crossing_cheb_inline.h",
    "src/momwire/_near_interface_point_core.h",
    "src/momwire/_near_buried_core.h",
    # The column machinery the near-interface core's twin reads (momwire#1512
    # B4a), shared with `_near_interface_accel`.
    "src/momwire/_near_interface_columns_inline.h",
    # The steepest-descent path both column twins read (momwire#1653).
    "src/momwire/_near_interface_sdp_inline.h",
    "src/momwire/_vmath_inline.h",
    "src/momwire/_razor_crossing_core.h",
    # The crossing fill's shared pieces, razor's and bs2's (momwire#1517 step 4).
    "src/momwire/_crossing_shared_inline.h",
    "src/momwire/_crossing_split_inline.h",
    # The cross family's keyed triples (momwire#2237 step 6): the class map
    # the binding (`_accel_triple_keys.cpp`) and bs2's crossing serve share.
    "src/momwire/_triple_keys_core.h",
    "src/momwire/_razor_wire_loading_core.h",
    # The exact ring kernel's point moments, Python-free (momwire#1479): the
    # text `_accel_exact_kernel_point.cpp` and its core twin both compile,
    # and razor's exact-kernel plan and correction for the C++ route.
    "src/momwire/_exact_kernel_point_inline.h",
    "src/momwire/_exact_kernel_point_core.h",
    # The k-series' shared text and its Python-free twin (momwire#1454):
    # `_accel_exact_kernel_series.cpp` compiles the same text.
    "src/momwire/_exact_kernel_series_inline.h",
    "src/momwire/_exact_kernel_series_core.h",
    # The coaxial pair moments' shared text and its Python-free twin
    # (momwire#1517 step 0): `_accel_exact_kernel.cpp` compiles the same text.
    "src/momwire/_exact_kernel_coaxial_inline.h",
    "src/momwire/_exact_kernel_coaxial_core.h",
    "src/momwire/_razor_exact_core.h",
    # razor2p's bent-pair correction (momwire#2494) and the pair loop it
    # shares with `_accel_bend_exact_kernel.cpp`.
    "src/momwire/_razor_bend_core.h",
    "src/momwire/_bend_exact_kernel_inline.h",
    # A kernel's throw carried out of a parallel region (momwire#2565),
    # included by every TU that compiles the exact-kernel texts above.
    "src/momwire/_omp_first_error.h",
    # The frozen Gauss-Legendre rules, generated from `_leggauss_table.py`
    # (scripts/gen_leggauss_header.py), read by the front half.
    "src/momwire/_leggauss_table.h",
    # pybind11's array vocabulary without Python, its numpy seam, and the
    # B-spline core's entry points (momwire#1517 step 0).
    "src/momwire/_mw_nd.h",
    "src/momwire/_mw_nd_binding.h",
    # the executable fill host that recycles its large arrays (momwire#2256)
    "src/momwire/_mw_nd_recycle.h",
    "src/momwire/_bspline_core.h",
    "src/momwire/_nec5_deck_core.h",
    "src/momwire/_nec4_deck_core.h",
    "src/momwire/_nec4_seam_core.h",
    "src/momwire/_nec4_build_core.h",
    "src/momwire/_nec4_printout_core.h",
    "src/momwire/_sinusoidal_front_core.h",
    "src/momwire/_sinusoidal_fill_core.h",
    # momwire#1911 in C++: the sinusoidal pair reuse's adapter to the common
    # core (its keys, plans and fused reduction), and the grouping its
    # census's tables are.
    "src/momwire/_sin_pair_reuse_core.h",
    "src/momwire/_int_groups_core.h",
    # momwire#2289: the TripleMemo store as `_accel_aca.cpp` reaches it.
    "src/momwire/_triple_table_bridge.h",
    "src/momwire/_sinusoidal_transmitted_core.h",
    # numpy's complex sin / cos / log as the C library's (momwire#1607 B6a).
    "src/momwire/_libm_complex_inline.h",
    "src/momwire/_bspline_nec4_run_core.h",
    "src/momwire/_sinusoidal_crossing_core.h",
    "src/momwire/_nec4_run_core.h",
    "src/momwire/_sinusoidal_run_core.h",
    "src/momwire/_nec5_seam_core.h",
    "src/momwire/_nec5_razor_seam_core.h",
    "src/momwire/_nec5_bspline_seam_core.h",
    "src/momwire/_bspline_front_core.h",
    "src/momwire/_bspline_fill_core.h",
    # bs2's close off-edge pairs (momwire#2296), included by
    # `_accel_bspline.cpp` and `_nec5_bspline_printout_core.cpp`.
    "src/momwire/_bspline_close_pairs_inline.h",
    "src/momwire/_bspline_crossing_core.h",
    "src/momwire/_nec5_bspline_printout_core.h",
    "src/momwire/_nec5_printout_core.h",
    "src/momwire/_nec5_razor_printout_core.h",
    "src/momwire/_somm_kernel_core.h",
    "src/momwire/_somm_proj_core.h",
    "src/momwire/_somm_remainder_core.h",
    "src/momwire/_somm_pairs_core.h",
    "src/momwire/_remainder_graded_core.h",
    "src/momwire/_somm_pairs_owned_core.h",
    "src/momwire/_somm_grid_core.h",
    "src/momwire/_cpu_count.h",
    "src/momwire/_thread_policy.h",
    "src/momwire/_accel_somm_proj_py.h",
]

# The accelerator's translation units (momwire#687). The monolith was one
# ~8,000-line TU, so a one-line edit anywhere recompiled all of it; these are
# cut along the sections' own boundaries and compile independently. The thin
# `_accelerators.cpp` holds only PYBIND11_MODULE and calls each section's
# `register_*`, so every kernel keeps internal linkage inside its own TU.
_ACCEL_SOURCES = [
    "src/momwire/_accelerators.cpp",
    "src/momwire/_accel_bspline.cpp",
    # The B-spline kernels with no Python in their signatures or includes
    # (momwire#1517 step 0); `_accel_bspline.cpp` is their binding. The
    # extension TU's kernel text, moved verbatim, over `_mw_nd.h`'s arrays.
    "src/momwire/_bspline_core.cpp",
    # The point-matched sinusoidal kernels, Python-free (momwire#1607 B1);
    # `_accel_sinusoidal.cpp` binds them.
    "src/momwire/_sinusoidal_core.cpp",
    # The Sinusoidal-Galerkin far fills, Python-free (momwire#1718 S1): the
    # extension TU's text, moved verbatim; `_accel_sinusoidal.cpp` binds them.
    "src/momwire/_sinusoidal_galerkin_core.cpp",
    "src/momwire/_accel_sinusoidal.cpp",
    # momwire#1644: the NEC-4 dialect's radius-step junction (its kernel, the
    # end-cap field, the junction-charge solve) and their binding. Their own
    # TUs so that no existing kernel's codegen can move with them.
    "src/momwire/_sinusoidal_nec4_core.cpp",
    "src/momwire/_accel_sinusoidal_nec4.cpp",
    # NEC-2's interaction approximation, its kernel and its
    # binding, in their own TUs for the same reason.
    "src/momwire/_sinusoidal_far_core.cpp",
    "src/momwire/_accel_sinusoidal_far.cpp",
    "src/momwire/_accel_somm.cpp",
    # The Sommerfeld near-field remainder (`_field_point`), one spelled
    # kernel rather than numpy's CPU-dependent arctan2 and einsum; its
    # binding is in `_accel_somm.cpp`.
    "src/momwire/_somm_field_core.cpp",
    # momwire#1479 Sommerfeld S2: the six-integral kernel with no Python in it
    # (`_accel_somm.cpp` is its binding), so the standalone executable links
    # it. It includes `_mw_core.h` for the binding TU's `omp declare simd`
    # set, so its codegen is the kernel's own (momwire#1194).
    "src/momwire/_somm_kernel_core.cpp",
    # S3: the remainder's projection and moment reduction, likewise
    # (`_accel_somm.cpp` / `_accel_mw568.cpp` bind them).
    "src/momwire/_somm_proj_core.cpp",
    # The B-spline remainder block's kernel (momwire#1517 step 3);
    # `_accel_somm.cpp` binds it.
    "src/momwire/_somm_remainder_core.cpp",
    # The graded rule's inner integral and the pair-order scan (momwire#1517
    # step 3); `_accel_somm_pairs.cpp` / `_accel_qp_pairs.cpp` bind them.
    "src/momwire/_somm_pairs_core.cpp",
    # The remainder's per-pair rule, one core for bs2 and razor2p
    # (momwire#2298): the graded panels' layout and the point observers'
    # listing and moments. Its own TU: it calls the kernels above across a
    # TU boundary.
    "src/momwire/_remainder_graded_core.cpp",
    # The owned-pair projection, its own TU for `proj_one`'s inlining
    # (momwire#1718 S5b); `_accel_somm_pairs.cpp` binds it.
    "src/momwire/_somm_pairs_owned_core.cpp",
    # The below/below remainder's projection, Python-free (momwire#1512 B2):
    # the kernel `remainder_field_proj_batch_below` binds, moved verbatim.
    "src/momwire/_somm_below_proj_core.cpp",
    # The below/below grid's state, key and sources (momwire#1512 B2; its
    # fill is B5's). No float arithmetic beyond the key.
    "src/momwire/_somm_below_grid_core.cpp",
    # B5: the below/below table filled with no Python (the integrand and the
    # one-node contour are `_somm_below_six_inline.h`, which
    # `_accel_mw568.cpp` includes too: one code, one set of bits).
    "src/momwire/_somm_below_fill_core.cpp",
    # momwire#1718 S12: the transmitted table and projection with no Python
    # (the integrand, node and pair kernel are `_somm_transmitted_six_
    # inline.h`, which `_accel_mw568.cpp` includes too); `_accel_near_
    # buried.cpp` binds it for the unit gates.
    "src/momwire/_somm_transmitted_core.cpp",
    # S3: the grid itself, which the C++ front half builds for the composing
    # ground (`_razor_front_core.cpp`, linked here as well).
    "src/momwire/_somm_grid_core.cpp",
    # The thread teams' CPU counts (the affinity mask; momwire#1952): the
    # one TU that includes <windows.h>, so its macros reach no kernel.
    "src/momwire/_cpu_count_core.cpp",
    "src/momwire/_accel_mw568.cpp",
    "src/momwire/_accel_razor.cpp",
    # The razor kernels with no Python in their signatures or includes;
    # _accel_razor.cpp is their binding. A core TU is a kernel TU like any
    # other here (its own object, the same flags); what makes it core is
    # that it includes no Python or pybind11 header, which
    # tests/test_razor_core_standalone.py holds to.
    "src/momwire/_razor_core.cpp",
    # momwire#1201: its own TU so a new caller of the inline `proj_one`
    # cannot move the codegen of the _accel_somm.cpp kernels (momwire#1194).
    "src/momwire/_accel_somm_pairs.cpp",
    # Design D4: razor's complex-k bracket. Its own TU because it declares
    # `exp` as `omp declare simd`, which is TU-wide and, in the razor TU,
    # changed the codegen of kernels it was not meant for.
    "src/momwire/_accel_razor_cplx.cpp",
    # momwire#1224: the complex-k Galerkin far fill's transcendental sweep.
    # Its own TU for the razor bracket's reason: it declares `exp` as
    # `omp declare simd`, which is TU-wide, and the sinusoidal TU's real
    # fill is byte-frozen.
    "src/momwire/_accel_sinusoidal_cplx.cpp",
    # momwire#1224: exact-equality grouping by hashing (the crossing fill's
    # dedups). No floating-point arithmetic, and its own TU regardless.
    "src/momwire/_accel_factorize.cpp",
    # momwire#2237: the cross family's keyed triples in one pass (the key,
    # the class map, the representatives and their groups). Its own TU: its
    # float arithmetic is `_key_round`'s numpy order, nothing else.
    "src/momwire/_accel_triple_keys.cpp",
    # momwire#1224: the crossing main sandwich's left products read straight
    # from the product tiles. Its own TU: it does float arithmetic whose
    # order is the numpy route's, and nothing else may move its codegen.
    "src/momwire/_accel_left_gather.cpp",
    # momwire#1290: razor's T2 rows and the block's final combination. Its
    # own TU for the left gather's reason: its float order is the numpy
    # route's, derived term by term, and nothing else may move its codegen.
    "src/momwire/_accel_razor_t2.cpp",
    # Its core, isolated for the same reason.
    "src/momwire/_razor_t2_core.cpp",
    # momwire#1290: SG's band scatter in `np.add.at`'s order. Its own TU: its
    # bits are that order's, and nothing else may move its codegen.
    "src/momwire/_accel_row_scatter.cpp",
    # momwire#1905: the sinusoidal fill's Φ → Z reduction in scipy's
    # `csr_matvecs` order, threaded over observer rows. Its own TU for the
    # row scatter's reason: its bits are that order's.
    "src/momwire/_accel_phi_reduce.cpp",
    # momwire#1916: `_lapack.solve`'s copy, finiteness check and 1-norm in
    # one threaded pass. Its own TU: a copy and lange's sum order, nothing
    # else may move its codegen.
    "src/momwire/_accel_solve_prep.cpp",
    # momwire#1916: pair_reuse's class gather fused into the Φ → Z
    # reduction (`reduce_phi_band`'s order). Its own TU for the reduction's
    # reason: its bits are that order's.
    "src/momwire/_accel_sin_pair_reuse.cpp",
    # momwire#1911: that reduction, and the sinusoidal adapter to the common
    # reuse core (its keys, the census it instantiates, its plans),
    # Python-free; the binding above (the Python route) and the C++ fill call
    # it. Its own TU: the keys in numpy's order, unfused, and the
    # reduction's fixed order, nothing else.
    "src/momwire/_sin_pair_reuse_core.cpp",
    # The remainder order's per-source scan (`_quadrature.remainder_qp_pairs`).
    # Its own TU so that no existing kernel's codegen can move with it.
    "src/momwire/_accel_qp_pairs.cpp",
    # momwire#1410: the exact ring kernel's coaxial pair moments and their
    # row-window dedup. Its own TU so that no existing kernel's codegen can
    # move with it (momwire#1187).
    "src/momwire/_accel_exact_kernel.cpp",
    # momwire#1433: the exact ring kernel's point moments (razor2p, and the
    # point-tested families after it). Its own TU for 1410's reason; the
    # kernel itself is the shared `_exact_kernel_ring_inline.h`.
    "src/momwire/_accel_exact_kernel_point.cpp",
    # momwire#2494: those point moments over a list of bent pairs, each with
    # its own observer ring radius (`bend_exact_kernel`). Its own TU for
    # 1410's reason.
    "src/momwire/_accel_bend_exact_kernel.cpp",
    # momwire#2497: the bs2 bend plan's geometry passes (the pair search and
    # the inside weight). Its own TU for 1410's reason.
    "src/momwire/_accel_bend_bs2.cpp",
    # momwire#2497: their Python-free core, with the plan and the moments the
    # executables' bs2 route runs (the binding above calls the same text).
    # Its own TU for 1410's reason.
    "src/momwire/_bend_bs2_core.cpp",
    # momwire#1454: the same point moments as a power series in k with
    # geometry-only coefficients. Its own TU for 1410's reason.
    "src/momwire/_accel_exact_kernel_series.cpp",
    # momwire#1497: the fused elementwise complex multiply (`_cmul.cmul`). Its
    # own TU so that no existing kernel's codegen can move with it.
    "src/momwire/_accel_cmul.cpp",
    # momwire#2289: the crossing fill's far-block ACA through the fill's memo.
    "src/momwire/_accel_aca.cpp",
    # The razor2p solve prototype: every fill window and the LU in one C++
    # call (`_razor_solve_core.cpp`, Python-free) and its binding. Their own
    # TUs: they only CALL the razor kernels, across a TU boundary, so no
    # kernel's codegen can move with them (momwire#1187).
    "src/momwire/_razor_solve_core.cpp",
    # momwire#1971: fill-pair reuse (the plan, the class values, the
    # windows' gathers), Python-free; the solve core calls it and
    # `_accel_razor_solve.cpp` binds it for the Python route. Its own TU: it
    # only CALLS the kernels, across a TU boundary.
    "src/momwire/_razor_pair_reuse_core.cpp",
    # momwire#2063: the common pair-reuse core under razor2p's and the
    # sinusoidal adapters (the groups, the budgets and declines, the plan
    # cache, the fill report's wire map). Its own TU: integers only; the
    # census and gather templates it declares are instantiated in each
    # adapter's TU, beside the keys.
    "src/momwire/_pair_reuse_core.cpp",
    # momwire#2063 stage 3: bs2's adapter to the common core (its key, the
    # census it instantiates, the gather's layout, the remainder's block map)
    # and its binding. Their own TUs: they call no kernel (Python evaluates
    # the representatives with the shipped off-edge fill), and the key's
    # arithmetic is compiled beside nothing else.
    "src/momwire/_bspline_pair_reuse_core.cpp",
    "src/momwire/_accel_bspline_pair_reuse.cpp",
    # The razor2p FRONT half (construction, geometry, the prepared tables,
    # the port columns), Python-free; `_accel_razor_solve.cpp` binds it too.
    # Its own TU: it calls no kernel and no kernel calls it.
    "src/momwire/_razor_front_core.cpp",
    # razor2p's BURIED fill (momwire#1512 step 3): the media's own fronts,
    # their fold, the cross blocks; Python-free. Its own TU: it only calls
    # the kernels and the solve core, across TU boundaries.
    "src/momwire/_razor_buried_core.cpp",
    # The crossing blocks and the designed near-interface tables they read
    # (momwire#1512 B4), Python-free, and the twin itself for this module.
    "src/momwire/_razor_crossing_core.cpp",
    "src/momwire/_near_interface_eval.cpp",
    "src/momwire/_near_interface_core.cpp",
    # The point-observer column twin, Python-free (momwire#1653), for the
    # buried near-field readout; its own TU (its own renamed xsf copy).
    "src/momwire/_near_interface_point_core.cpp",
    # The buried near-field readout (momwire#1653), Python-free, and its
    # binding (`near_buried_parts`); the executables link the core.
    "src/momwire/_near_buried_core.cpp",
    "src/momwire/_accel_near_buried.cpp",
    # The front half's exact ring kernel (momwire#1479): the plan and the
    # correction, and the point moments' Python-free twin of
    # `_accel_exact_kernel_point.cpp` (the same inline text, so the same
    # bits). Their own TUs for 1410's reason.
    "src/momwire/_razor_exact_core.cpp",
    "src/momwire/_exact_kernel_point_core.cpp",
    # The k-series' Python-free twin of `_accel_exact_kernel_series.cpp`
    # (momwire#1454, the opt-in `exact_kernel_series`): the same inline text,
    # so the same bits. Its own TU for 1410's reason.
    "src/momwire/_exact_kernel_series_core.cpp",
    # razor2p's `bend_exact_kernel` (momwire#2494) on the front half's fill:
    # the plan and the correction, over `_bend_exact_kernel_inline.h`, the
    # pair loop `_accel_bend_exact_kernel.cpp` compiles (the same bits). Its
    # own TU for 1410's reason.
    "src/momwire/_razor_bend_core.cpp",
    # The coaxial pair moments' Python-free twin of `_accel_exact_kernel.cpp`
    # (the same inline text, so the same bits): the B-spline basis' exact
    # kernel for the standalone path (momwire#1517 step 0). Its own TU for
    # 1410's reason.
    "src/momwire/_exact_kernel_coaxial_core.cpp",
    "src/momwire/_accel_razor_solve.cpp",
    # The NEC-5 deck reader (unit 2a of the standalone razor2p executable):
    # `deck/_nec5.py` and the EZNEC seam's text-level front in C++, Python-
    # free, and its test-facing binding. Their own TUs: no float arithmetic
    # beyond parsing, and nothing calls them on the default path.
    "src/momwire/_nec5_deck_core.cpp",
    # The nec2 / nec4 deck reader (momwire#1607 A1, the NEC-4.2-dialect
    # executables' first unit): `deck/_nec2.py`, its geometry and the
    # `deck/_nec4.py` deltas in C++, Python-free; bound by the same TU below.
    "src/momwire/_nec4_deck_core.cpp",
    # The NEC-4.2 seam front (momwire#1607 A2): `_nec4.render` up to the
    # solve, over that reader.
    "src/momwire/_nec4_seam_core.cpp",
    # The NEC-4.2 build (momwire#1607 A2b): DeckSolver's construction and
    # the solver's constructor arguments, over that seam.
    "src/momwire/_nec4_build_core.cpp",
    # The NEC-4.2 printout writer (momwire#1607 A3), and its test-facing
    # binding (a Python Nec4Printout read into the C++ record).
    "src/momwire/_nec4_printout_core.cpp",
    # The sinusoidal front half over the NEC-4.2 build's solver arguments
    # (momwire#1607 B2).
    "src/momwire/_sinusoidal_front_core.cpp",
    # The sinusoidal free-space fill and port solve over it (momwire#1607 B3).
    "src/momwire/_sinusoidal_fill_core.cpp",
    # momwire#1718 S12: its transmitted pair classes on a mixed deck, its own
    # TU so the fill core's kernels keep their codegen.
    "src/momwire/_sinusoidal_transmitted_core.cpp",
    # The Sinusoidal-Galerkin C++ fill, run half and NEC-5 seam (momwire#1718
    # S2-S11) had no Python or exe caller and were removed; last present at
    # 4ec7912d (git show 4ec7912d:<path> to recover).
    "src/momwire/_sinusoidal_crossing_core.cpp",
    # The NEC-4.2 run half and the sinusoidal basis' answers to it
    # (momwire#1607 B4a).
    "src/momwire/_nec4_run_core.cpp",
    "src/momwire/_sinusoidal_run_core.cpp",
    # The B-spline basis' answers to it (momwire#1607 Phase C1): bs2's own
    # front, fill and readouts on the slot's build.
    "src/momwire/_bspline_nec4_run_core.cpp",
    "src/momwire/_accel_nec4_printout.cpp",
    "src/momwire/_accel_nec5_deck.cpp",
    # The NEC-5 seam's structure half (unit 2b): the scope ladder, the mesh
    # and the ports, for any basis (`_nec5_seam_core.cpp`), and razor2p's
    # answers to what a basis decides, deck -> RazorSolver's arguments
    # (`_nec5_razor_seam_core.cpp`, momwire#1517 step 0); Python-free, and
    # `_accel_razor_solve.cpp` binds them. Their own TUs: O(N) geometry, and
    # nothing calls them on the default path.
    "src/momwire/_nec5_seam_core.cpp",
    "src/momwire/_nec5_razor_seam_core.cpp",
    # momwire#1517 step 1: the bspline seam engine.
    "src/momwire/_nec5_bspline_seam_core.cpp",
    "src/momwire/_bspline_front_core.cpp",
    "src/momwire/_bspline_fill_core.cpp",
    "src/momwire/_bspline_crossing_core.cpp",
    "src/momwire/_nec5_bspline_printout_core.cpp",
    # The run half and the printout writer (unit 3a): deck text to the
    # printout's bytes, Python-free, for any basis (`_nec5_printout_core.cpp`),
    # and razor2p's answers to what the solver is asked
    # (`_nec5_razor_printout_core.cpp`, momwire#1517 step 0). Nothing binds
    # them yet (the standalone driver is their caller); they are built here so
    # every platform's toolchain compiles them. Their own TUs: nothing calls
    # them on the default path.
    "src/momwire/_nec5_printout_core.cpp",
    "src/momwire/_nec5_razor_printout_core.cpp",
    # WIRE loading for that C++ path (LD 5 skin effect through the vendored
    # xsf's `cyl_bessel_ie`, scipy.special.ive's own code; LD 2 / LD 3
    # per-metre RLC), Python-free. The ONE TU of this extension that
    # includes xsf: its headers define functions non-inline.
    "src/momwire/_razor_wire_loading_core.cpp",
]

# Same staleness rationale for the near-interface twin: the contour engine
# header AND every vendored xsf header are dependencies, or editing (or
# re-vendoring) one silently re-installs the old binary.
_NEAR_HEADERS = [
    "src/momwire/_contour_engine_inline.h",
    "src/momwire/_somm_below_six_inline.h",
    # The shared branch cut (#714) -- this extension carries the third
    # call site, so an edit to it must rebuild this .so too.
    "src/momwire/_branch_cut_inline.h",
    # The contour engine's complex division (momwire#1441).
    "src/momwire/_cdiv_inline.h",
    # The contour engine's fused multiply-adds (momwire#1194).
    "src/momwire/_fma_inline.h",
    # The contour engine's lane hook and the Bessel lanes the column rule
    # uses (momwire#1441 step 3).
    "src/momwire/_somm_lanes_inline.h",
    "src/momwire/_contour_lanes_inline.h",
    # The column machinery both TUs of this extension share (momwire#1224).
    "src/momwire/_near_interface_columns_inline.h",
    # The steepest-descent path both column twins read (momwire#1653).
    "src/momwire/_near_interface_sdp_inline.h",
    "src/momwire/_vmath_inline.h",
    # The Python-free column twin and sheet interpolator's interface
    # (momwire#1512 B4a), which this extension binds.
    "src/momwire/_near_interface_core.h",
    # The point-observer twin's Python-free core (momwire#1653), which the
    # point extension binds.
    "src/momwire/_near_interface_point_core.h",
    # The SIMD lane layer (momwire#1372): the sheet's fixed-width cell sum.
    "src/momwire/_lanes.h",
] + sorted(glob.glob("extern/xsf/include/xsf/**/*.h", recursive=True))


# Compile the accelerator's translation units concurrently (momwire#687). With
# the old single-TU monolith this bought nothing; with the split it is what
# makes a COLD build -- CI's first run, and every wheel-matrix job -- cheaper
# rather than merely no worse, since splitting a TU adds total compiler work
# (the shared preamble is parsed once per TU) even as it shrinks the
# incremental edit. How many at once is `src/momwire/_build_jobs.py`'s rule:
# MOMWIRE_BUILD_JOBS if set, else the physical cores, capped by the memory
# available at 1 GiB per compiler; `MOMWIRE_BUILD_JOBS=1` compiles serially.
# Loaded by path: momwire is not importable while it is being built.
# GCC/clang only: MSVC's compiler class overrides the compile() this patches,
# so on Windows the parallelism comes from /MP in extra_compile_args above.
def _load_build_jobs():
    import importlib.util

    path = Path(__file__).resolve().parent / "src" / "momwire" / "_build_jobs.py"
    spec = importlib.util.spec_from_file_location("_momwire_build_jobs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_jobs()


ParallelCompile(default=_load_build_jobs()).install()

# ---------------------------------------------------------------------------
# The double build (momwire#1032)
# ---------------------------------------------------------------------------
#
# A wheel built `/arch:AVX2` (MSVC) or `-mavx2 -mfma` (GCC) LOADS on a CPU that
# predates those instructions and then dies the first time a vectorized loop
# runs: STATUS_ILLEGAL_INSTRUCTION (0xC000001D) on Windows, SIGILL on Linux, no
# traceback. `except ImportError` cannot catch a hardware fault, so the
# pure-Python fallback never ran and the process simply vanished — three days
# of a user's time on the QRZ thread.
#
# So on x86 both extensions are compiled TWICE from the same sources: once with
# today's flags (`_avx2`) and once at the x86-64 baseline (`_sse2`), and
# `momwire._accel` picks by a CPU-feature check before importing either. The
# wheel roughly doubles in size; that is the whole cost.
#
# NOT on macOS or non-x86: setup.py's darwin branch passes no AVX flag on
# either Mac arch (it is the simple-pragmas port), and no other architecture
# has AVX2 to ask for. Those keep the single, unsuffixed extension they have
# always had — the loader falls back to that name, so an existing install and
# a cross-built wheel both keep working.
# `_X86_MACHINES` is defined above the platform branch, which reads it too.
_DOUBLE_BUILD = platform.machine().lower() in _X86_MACHINES and sys.platform != "darwin"

# What makes a build AVX2. Removing these leaves each compiler at its own
# x86-64 default, which IS the SSE2 baseline: MSVC x64 has no /arch below
# AVX, and GCC's x86-64 target implies SSE2.
_AVX2_ONLY_FLAGS = {"/arch:AVX2", "-mavx2", "-mfma"}


def _baseline(args):
    """`args` with the AVX2-specific flags removed, order otherwise intact."""
    return [a for a in args if a not in _AVX2_ONLY_FLAGS]


def _variant(base_name, suffix, sources, *, depends, compile_args, include_dirs=None):
    """One Pybind11Extension for one (module, instruction-set) pair.

    `define_macros` is what makes two extensions from one source legal:
    `PYBIND11_MODULE(MOMWIRE_MODULE_NAME, m)` pastes this token into the init
    symbol, so each variant exports its own `PyInit_...`. Without it both
    builds export `PyInit__accelerators` and the second cannot be imported
    under its own name at all.
    """
    name = base_name + suffix
    return Pybind11Extension(
        f"momwire.{name}",
        sources,
        depends=depends,
        include_dirs=include_dirs or [],
        extra_compile_args=compile_args,
        extra_link_args=extra_link_args,
        define_macros=[("MOMWIRE_MODULE_NAME", name)],
    )


if _DOUBLE_BUILD:
    _VARIANTS = (
        ("_avx2", extra_compile_args, _near_compile_args),
        ("_sse2", _baseline(extra_compile_args), _baseline(_near_compile_args)),
    )
else:
    _VARIANTS = (("", extra_compile_args, _near_compile_args),)

ext_modules = []
for _suffix, _accel_args, _near_args in _VARIANTS:
    ext_modules.append(
        _variant(
            "_accelerators",
            _suffix,
            _ACCEL_SOURCES,
            depends=_ACCEL_HEADERS,
            compile_args=_accel_args,
            include_dirs=["extern/xsf/include"],
        )
    )
    ext_modules.append(
        _variant(
            "_near_interface_accel",
            _suffix,
            [
                "src/momwire/_near_interface_accel.cpp",
                "src/momwire/_near_interface_core.cpp",
            ],
            depends=_NEAR_HEADERS,
            compile_args=_near_args,
            include_dirs=["extern/xsf/include"],
        )
    )
    # momwire#1224: the point-observer column twin. Its own extension, not a
    # second TU of the one above: the vendored xsf headers define functions
    # non-inline, so two TUs including them cannot link into one module.
    ext_modules.append(
        _variant(
            "_near_interface_point_accel",
            _suffix,
            [
                "src/momwire/_near_interface_point_accel.cpp",
                "src/momwire/_near_interface_point_core.cpp",
            ],
            depends=_NEAR_HEADERS,
            compile_args=_near_args,
            include_dirs=["extern/xsf/include"],
        )
    )

# CI only (momwire#2227): install on top of extensions already built from this
# commit and copied into src/momwire, compiling nothing. An editable install
# always rebuilds its extensions (it builds into a temporary directory), so
# leaving them out is the only way to reuse them. standalone.yml's two Windows
# launcher jobs set this; nothing else should. A missing one is an error here,
# not a silent pure-Python install.
if os.environ.get("MOMWIRE_PREBUILT_ACCEL") == "1":
    _pkg = Path(__file__).resolve().parent / "src" / "momwire"
    _ext = sysconfig.get_config_var("EXT_SUFFIX")
    _missing = [
        e.name
        for e in ext_modules
        if not (_pkg / (e.name.rsplit(".", 1)[-1] + _ext)).is_file()
    ]
    if _missing:
        raise SystemExit(f"MOMWIRE_PREBUILT_ACCEL=1, but not built: {_missing}")
    ext_modules = []

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": OptionalBuildExt},
    # Listed explicitly rather than discovered: the list is short, and an
    # explicit one cannot silently ship a stray directory under src/.
    # Enumerated, so tests/test_portal_shared.py::
    # test_every_momwire_subpackage_is_shipped can hold this list to the
    # tree: momwire.serve was created (#719 U4) without an entry here, every
    # non-editable install lost the subpackage, and the first thing to
    # notice was the Windows freeze canary two PRs later (#718 phase 2) —
    # the editable dev install never sees this class of breakage.
    packages=[
        "momwire",
        "momwire.deck",
        "momwire.dropin",
        "momwire.dropin.nec2c",
        "momwire.dropin.nec5",
        # momwire#1831: the old names, kept importable as shims onto
        # momwire.dropin for antennaknobs and the scripts.
        "momwire.eznec",
        "momwire.networks",
        "momwire.portal",
        "momwire.serve",
    ],
    # The `momwire-nec2c-shared` client (issue #379). A top-level MODULE rather
    # than part of the package on purpose: its whole value is that running it
    # imports neither `momwire` nor NumPy, and a module inside the package
    # would import `momwire/__init__.py` to get there.
    py_modules=[
        "momwire_nec2c_client",
        # Its mechanics (#718 phase 2): the shared finding-the-server module
        # both thin clients import — same stdlib-only rule, same reason.
        "momwire_serve_client",
        # The EZNEC leg's thin client (momwire#532), same top-level rule.
        "momwire_eznec_client",
    ],
    package_dir={"": "src/"},
)
