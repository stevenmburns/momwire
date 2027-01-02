// momwire#2494 (`bend_exact_kernel`): the exact ring kernel's point moments
// over a LIST of (observer, source segment) pairs, each with its own
// observer ring radius a1 and source radius a2. One text for both callers:
// the extension's binding (`_accel_bend_exact_kernel.cpp`,
// `_bend_exact_kernel.pair_moments`) and the Python-free correction the
// executables run (`_razor_bend_core.cpp`), so the two compute the same bits.
//
// Included INSIDE each TU's namespace, after `_exact_kernel_ring_inline.h`,
// `_exact_kernel_table_inline.h`, `_exact_kernel_point_inline.h` (which
// defines `point_moments` and `resolve_threads`) and
// `_exact_kernel_cross_inline.h` (`point_moments2`).
//
// A pair whose a1 equals a2 (the observer's ring on the source's own
// radius, a bend's rho -> 0 limit) takes the one-radius moments with their
// exact log split: the two-radius rule has none, and its chunks start at
// |a1 - a2|. Each value is a function of its own pair alone, so the result
// is bit-stable whatever the thread count.

// O (nq, P) row-major: O[q * P + i] = N_q of pair i, q < nq <= MAXND.
static void bend_pair_moments(const double *C, const double *H, const double *A1,
                              const double *A2, int64_t P, double k, int nq, const Rules &R,
                              cd *O, int n_threads) {
    const int nt = resolve_threads(n_threads);
    (void)nt;  // a copy built without OpenMP runs the loop serially
    ::mw::OmpFirstError err;
#pragma omp parallel for schedule(dynamic, 16) num_threads(nt)
    for (int64_t i = 0; i < P; ++i)
        err.run(i, [&] {
            cd M[MAXND];
            if (A1[i] == A2[i])
                point_moments(C[i], H[i], nq, A2[i], k, R, M);
            else
                point_moments2(C[i], H[i], A1[i], A2[i], k, nq, R, M);
            for (int q = 0; q < nq; ++q) O[q * P + i] = M[q];
        });
    err.rethrow();
}
