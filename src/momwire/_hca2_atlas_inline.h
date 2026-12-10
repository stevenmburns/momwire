// STUDY ONLY (hca2-1209): the half-space Chebyshev atlas (HCA), VECTORISED
// reader. Never upstream.
//
// The atlas is the table scratch/hca-1208/stage1.py writes ("HCA1" files):
// tensor Chebyshev leaves of momwire's four NEC-2 surfaces (quasi-static
// image subtracted, phase divided out) over (R1, theta) polar boxes, or
// (log rho, h) slabs past R1 = 1.2 m below. This reader replaces the
// probe-0 reader (`_hca_study_inline.h`, a linear leaf scan):
//
//  * O(1) leaf location: a polar read's dyadic shell is the binary exponent of
//    R1 / R_base (frexp, no log); a slab read's is that of rho / rho_0. Each
//    shell carries a small uniform cell grid whose cells list the (at most
//    MAXC) leaves that meet them; a read checks those boxes, then the two
//    neighbouring shells (rounding at a shell edge), then misses.
//  * The four complex surfaces of a read are evaluated together: a leaf's
//    coefficients are stored (i, j, 8 doubles), so a coefficient step is two
//    4-lane FMAs (AVX2), four 2-lane products (SSE2) or eight scalar ones.
//  * Batched entry points (`eval_soa`) take many (rho, h) reads per call and
//    write the surfaces structure-of-arrays, the layout the shipped lanes'
//    projection stage reads, so the projection stays vectorised.
//
// Paths: the best the build has (AVX2+FMA, else SSE2, else scalar), or
// MW_HCA2_PATH=avx2|sse2|scalar at run time (study comparisons). The paths
// agree to ~1e-15 relative, not bit for bit.
//
// A read the atlas does not hold (outside its leaves) goes to the family's
// exact pointwise evaluator (above: momwire's six integrals at
// MW_HCA2_MISS_RTOL, default 1e-11; below: `somm_below::iv_surfaces`), and is
// counted. With the atlas on, the shipped lazy grids are never filled
// (`somm_core::ensure_nodes` and the below remainder's fill skip), so a read
// that reached a grid node would read NaN: every read goes through here.
//
// Env: MW_HCA2_ABOVE=<file>, MW_HCA2_BELOW=<file>, MW_HCA2_PATH, MW_HCA2_MISS_RTOL,
// MW_HCA2_STATS=1 (counters at exit).
#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#ifndef HCA2_NO_EXACT
#include "_somm_kernel_core.h"
#include "_somm_below_fill_core.h"
#endif

namespace hca2 {

using cd = std::complex<double>;

constexpr int MAXC = 6;     // candidate leaves per cell
constexpr int MAXP = 40;    // highest degree a leaf may carry
constexpr int CELLS = 64;   // cells across a shell, per axis, at most

enum Path : int { P_SCALAR = 0, P_SSE2 = 1, P_AVX2 = 2 };

inline int best_path() {
#if defined(__AVX2__) && defined(__FMA__)
    return P_AVX2;
#elif defined(__SSE2__) || defined(_M_X64)
    return P_SSE2;
#else
    return P_SCALAR;
#endif
}

struct Leaf {
    double a0, a1, b0, b1;  // box
    double ca, sa, cb, sb;  // x = (a - ca) * sa  in [-1, 1]
    int pa, pb;
    size_t off;  // into Table::coef, doubles
};

struct Shell {
    double a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0, ia = 0, ib = 0;
    int na = 0, nb = 0;
    size_t cell0 = 0;
    bool used = false;
};

struct Cell {
    int32_t c[MAXC];
};

// Per-thread counters, summed at exit (an atomic per read contends at T=8).
struct Count {
    unsigned long long hit = 0, miss = 0, miss_small = 0, batch = 0;
};

struct Table {
    bool on = false;
    int fam = 0, split = 0, path = 0;
    std::vector<Leaf> leaves;
    std::vector<double> coef;
    // polar index: shell s holds R1 in [base 2^s, base 2^(s+1))
    double p_base = 0;
    std::vector<Shell> pshell;
    // slab index: shell s holds rho in [base 2^s, base 2^(s+1))
    double s_base = 0;
    std::vector<Shell> sshell;
    std::vector<Cell> cells;
    double rmin = 1e300, rmax = 0;
    // STUDY hca3-1209: core leaves, polar with a0 == 0 (R1 in [0, R0], the R1 = 0
    // Lobatto row from NEC eqs 169-172); not in the shell index, found by theta.
    std::vector<int> core;
    double core_r = 0;
    bool allmiss = false;  // STUDY hca3-1209 REF-X
    // the exact evaluator's parameters (set by the engine, see set_params)
    std::atomic<bool> params{false};
    cd eps_t;
    double k2 = 0, omega = 0, mu = 0, miss_rtol = 1e-11;
    std::mutex mu_counts;
    std::vector<Count *> counts;
};

inline void report();

inline int path_from_env() {
    const char *e = std::getenv("MW_HCA2_PATH");
    int p = best_path();
    if (e && *e) {
        if (!std::strcmp(e, "scalar")) p = P_SCALAR;
        else if (!std::strcmp(e, "sse2")) p = P_SSE2;
        else if (!std::strcmp(e, "avx2")) p = P_AVX2;
    }
    if (p > best_path()) p = best_path();
    return p;
}

// Shell s of base b holding value v (> 0): floor(log2(v / b)) by frexp.
inline int shell_of(double v, double b) {
    int e;
    std::frexp(v / b, &e);
    return e - 1;
}

inline void index_kind(Table &t, int kind, std::vector<Shell> &sh, double &base) {
    std::vector<int> ids;
    base = 1e300;
    // kind is stashed in the sign of pa during load (see load()); recover here
    for (size_t i = 0; i < t.leaves.size(); i++)
        if ((t.leaves[i].pa >= 0) == (kind == 0) && !(kind == 0 && t.leaves[i].a0 == 0.0))
            ids.push_back(static_cast<int>(i));
    if (ids.empty()) return;
    auto lo_of = [&](const Leaf &L) { return kind == 0 ? L.a0 : std::exp(L.a0); };
    for (int i : ids) base = std::min(base, lo_of(t.leaves[i]));
    // shell of each leaf from its low edge (exact doublings from the base;
    // the 1e-9 nudge keeps a rounded low edge in its own shell)
    int ns = 0;
    std::vector<int> sid(ids.size());
    for (size_t q = 0; q < ids.size(); q++) {
        const Leaf &L = t.leaves[ids[q]];
        sid[q] = shell_of(lo_of(L) * (1.0 + 1e-9), base);
        ns = std::max(ns, sid[q] + 1);
    }
    sh.assign(static_cast<size_t>(ns), Shell());
    std::vector<double> min_da(ns, 1e300), min_db(ns, 1e300);
    for (size_t q = 0; q < ids.size(); q++) {
        const Leaf &L = t.leaves[ids[q]];
        Shell &S = sh[sid[q]];
        if (!S.used) {
            S.a_lo = L.a0;
            S.a_hi = L.a1;
            S.b_lo = L.b0;
            S.b_hi = L.b1;
            S.used = true;
        }
        S.a_lo = std::min(S.a_lo, L.a0);
        S.a_hi = std::max(S.a_hi, L.a1);
        S.b_lo = std::min(S.b_lo, L.b0);
        S.b_hi = std::max(S.b_hi, L.b1);
        min_da[sid[q]] = std::min(min_da[sid[q]], L.a1 - L.a0);
        min_db[sid[q]] = std::min(min_db[sid[q]], L.b1 - L.b0);
    }
    for (int s = 0; s < ns; s++) {
        Shell &S = sh[s];
        if (!S.used) continue;
        S.na = std::max(1, std::min(CELLS, static_cast<int>(std::ceil((S.a_hi - S.a_lo) / min_da[s] - 1e-9))));
        S.nb = std::max(1, std::min(CELLS, static_cast<int>(std::ceil((S.b_hi - S.b_lo) / min_db[s] - 1e-9))));
        S.ia = S.na / (S.a_hi - S.a_lo);
        S.ib = S.nb / (S.b_hi - S.b_lo);
        S.cell0 = t.cells.size();
        Cell empty;
        for (int c = 0; c < MAXC; c++) empty.c[c] = -1;
        t.cells.resize(t.cells.size() + static_cast<size_t>(S.na) * S.nb, empty);
    }
    for (size_t q = 0; q < ids.size(); q++) {
        const Leaf &L = t.leaves[ids[q]];
        Shell &S = sh[sid[q]];
        auto clampi = [](int v, int n) { return v < 0 ? 0 : (v >= n ? n - 1 : v); };
        const int i0 = clampi(static_cast<int>(std::floor((L.a0 - S.a_lo) * S.ia)), S.na);
        const int i1 = clampi(static_cast<int>(std::floor((L.a1 - S.a_lo) * S.ia)), S.na);
        const int j0 = clampi(static_cast<int>(std::floor((L.b0 - S.b_lo) * S.ib)), S.nb);
        const int j1 = clampi(static_cast<int>(std::floor((L.b1 - S.b_lo) * S.ib)), S.nb);
        for (int i = i0; i <= i1; i++)
            for (int j = j0; j <= j1; j++) {
                Cell &C = t.cells[S.cell0 + static_cast<size_t>(i) * S.nb + j];
                int c = 0;
                while (c < MAXC && C.c[c] >= 0) c++;
                if (c == MAXC) {
                    std::fprintf(stderr, "HCA2: cell overflow (shell %d)\n", sid[q]);
                    std::abort();
                }
                C.c[c] = ids[q];
            }
    }
}

inline void cheb(double x, int p, double *T) {
    T[0] = 1.0;
    if (p >= 1) T[1] = x;
    const double x2 = 2.0 * x;
    for (int i = 2; i <= p; i++) T[i] = x2 * T[i - 1] - T[i - 2];
}

// Re-tiling (MW_HCA2_RETILE=k, MW_HCA2_TRUNC=eps): each leaf cut into k x k
// children, each child's coefficients taken from the PARENT polynomial at
// the child's Chebyshev-Lobatto nodes (no kernel evaluation: the child is
// the parent, re-expanded), then its trailing rows and columns dropped while
// their summed magnitude stays under eps times the child's largest
// coefficient. A smaller box needs a lower degree for the same accuracy, so a
// read sums fewer terms.
inline double cheb_val(const double *c, int na, int nb, double x, double y, int q) {
    double Ta[MAXP + 1], Tb[MAXP + 1];
    cheb(x, na - 1, Ta);
    cheb(y, nb - 1, Tb);
    double acc = 0;
    for (int i = 0; i < na; i++) {
        double r = 0;
        for (int j = 0; j < nb; j++) r += c[(static_cast<size_t>(i) * nb + j) * 8 + q] * Tb[j];
        acc += r * Ta[i];
    }
    return acc;
}

// STUDY hca3-1209: no loop vectorisation here -- the sse2 exe has no 2-lane libmvec cos
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
inline void retile(std::vector<Leaf> &leaves, std::vector<double> &coef, int k, double eps) {
    std::vector<Leaf> out;
    std::vector<double> oc;
    for (const Leaf &P : leaves) {
        const int na = (P.pa < 0 ? -1 - P.pa : P.pa) + 1, nb = P.pb + 1;
        const double *pc = coef.data() + P.off;
        for (int ci = 0; ci < k; ci++)
            for (int cj = 0; cj < k; cj++) {
                const double u0 = -1.0 + 2.0 * ci / k, u1 = -1.0 + 2.0 * (ci + 1) / k;
                const double v0 = -1.0 + 2.0 * cj / k, v1 = -1.0 + 2.0 * (cj + 1) / k;
                // values at the child's Lobatto nodes (in the parent's frame)
                const int pa = na - 1, pb = nb - 1;
                std::vector<double> xa(na), xb(nb);
                for (int i = 0; i < na; i++) xa[i] = pa ? std::cos(M_PI * i / pa) : 0.0;
                for (int j = 0; j < nb; j++) xb[j] = pb ? std::cos(M_PI * j / pb) : 0.0;
                std::vector<double> val(static_cast<size_t>(na) * nb * 8), cc(val.size(), 0.0);
                for (int i = 0; i < na; i++)
                    for (int j = 0; j < nb; j++)
                        for (int q = 0; q < 8; q++)
                            val[(static_cast<size_t>(i) * nb + j) * 8 + q] =
                                cheb_val(pc, na, nb, 0.5 * (u0 + u1) + 0.5 * (u1 - u0) * xa[i],
                                         0.5 * (v0 + v1) + 0.5 * (v1 - v0) * xb[j], q);
                // DCT-I both ways: values at x_i = cos(pi i / p) -> coefficients
                auto w = [](int i, int p) { return (i == 0 || i == p) ? 0.5 : 1.0; };
                for (int m = 0; m < na; m++)
                    for (int n = 0; n < nb; n++) {
                        double acc[8] = {};
                        for (int i = 0; i < na; i++) {
                            const double ta = pa ? w(i, pa) * std::cos(M_PI * m * i / pa) : 1.0;
                            for (int j = 0; j < nb; j++) {
                                const double tb = pb ? w(j, pb) * std::cos(M_PI * n * j / pb) : 1.0;
                                const double *v = &val[(static_cast<size_t>(i) * nb + j) * 8];
                                for (int q = 0; q < 8; q++) acc[q] += ta * tb * v[q];
                            }
                        }
                        const double sa = pa ? (2.0 / pa) * w(m, pa) : 1.0, sb = pb ? (2.0 / pb) * w(n, pb) : 1.0;
                        for (int q = 0; q < 8; q++) cc[(static_cast<size_t>(m) * nb + n) * 8 + q] = acc[q] * sa * sb;
                    }
                // truncation: drop the last row or column with the smaller sum
                // while the dropped total stays under eps * max|c|
                double mx = 0;
                for (double v : cc) mx = std::max(mx, std::abs(v));
                int qa = na, qb = nb;
                double dropped = 0;
                auto row_sum = [&](int i) { double s = 0; for (int j = 0; j < qb; j++) for (int q = 0; q < 8; q++) s += std::abs(cc[(static_cast<size_t>(i) * nb + j) * 8 + q]); return s; };
                auto col_sum = [&](int j) { double s = 0; for (int i = 0; i < qa; i++) for (int q = 0; q < 8; q++) s += std::abs(cc[(static_cast<size_t>(i) * nb + j) * 8 + q]); return s; };
                while (qa > 1 || qb > 1) {
                    const double rs = qa > 1 ? row_sum(qa - 1) : 1e300, cs = qb > 1 ? col_sum(qb - 1) : 1e300;
                    const double d = std::min(rs, cs);
                    if (dropped + d > eps * mx) break;
                    dropped += d;
                    if (rs <= cs) qa--; else qb--;
                }
                Leaf C = P;
                C.a0 = P.ca + u0 / P.sa;
                C.a1 = P.ca + u1 / P.sa;
                C.b0 = P.cb + v0 / P.sb;
                C.b1 = P.cb + v1 / P.sb;
                if (ci == k - 1) C.a1 = P.a1;
                if (cj == k - 1) C.b1 = P.b1;
                if (ci == 0) C.a0 = P.a0;
                if (cj == 0) C.b0 = P.b0;
                C.ca = 0.5 * (C.a0 + C.a1);
                C.sa = 2.0 / (C.a1 - C.a0);
                C.cb = 0.5 * (C.b0 + C.b1);
                C.sb = 2.0 / (C.b1 - C.b0);
                C.pa = P.pa < 0 ? -1 - (qa - 1) : qa - 1;
                C.pb = qb - 1;
                while (oc.size() % 4) oc.push_back(0.0);
                C.off = oc.size();
                for (int i = 0; i < qa; i++)
                    for (int j = 0; j < qb; j++)
                        for (int q = 0; q < 8; q++) oc.push_back(cc[(static_cast<size_t>(i) * nb + j) * 8 + q]);
                out.push_back(C);
            }
    }
    leaves.swap(out);
    coef.swap(oc);
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
inline void load(Table &t, const char *env, int want_fam) {
    const char *p = std::getenv(env);
    if (!p || !*p) return;
    FILE *f = std::fopen(p, "rb");
    if (!f) {
        std::fprintf(stderr, "HCA2: cannot open %s\n", p);
        std::abort();
    }
    char mg[4];
    int32_t hdr[3];
    if (std::fread(mg, 1, 4, f) != 4 || std::memcmp(mg, "HCA1", 4) != 0 || std::fread(hdr, 4, 3, f) != 3) {
        std::fprintf(stderr, "HCA2: bad table %s\n", p);
        std::abort();
    }
    t.fam = hdr[0];
    t.split = hdr[1];
    if (t.fam != want_fam) {
        std::fprintf(stderr, "HCA2: %s is family %d, wanted %d\n", p, t.fam, want_fam);
        std::abort();
    }
    for (int i = 0; i < hdr[2]; i++) {
        int32_t kind, pa, pb;
        double box[4];
        if (std::fread(&kind, 4, 1, f) != 1 || std::fread(box, 8, 4, f) != 4 || std::fread(&pa, 4, 1, f) != 1 ||
            std::fread(&pb, 4, 1, f) != 1) {
            std::fprintf(stderr, "HCA2: truncated %s\n", p);
            std::abort();
        }
        if (pa > MAXP || pb > MAXP) {
            std::fprintf(stderr, "HCA2: degree past %d in %s\n", MAXP, p);
            std::abort();
        }
        Leaf L;
        L.a0 = box[0];
        L.a1 = box[1];
        L.b0 = box[2];
        L.b1 = box[3];
        L.ca = 0.5 * (L.a0 + L.a1);
        L.sa = 2.0 / (L.a1 - L.a0);
        L.cb = 0.5 * (L.b0 + L.b1);
        L.sb = 2.0 / (L.b1 - L.b0);
        L.pa = kind == 0 ? pa : -1 - pa;  // the kind rides in pa's sign until indexed
        L.pb = pb;
        // pad each leaf to a 32-byte boundary (4 doubles)
        while (t.coef.size() % 4) t.coef.push_back(0.0);
        L.off = t.coef.size();
        const size_t n = static_cast<size_t>((pa + 1) * (pb + 1)) * 8;
        t.coef.resize(t.coef.size() + n);
        if (std::fread(t.coef.data() + L.off, sizeof(double), n, f) != n) {
            std::fprintf(stderr, "HCA2: truncated %s\n", p);
            std::abort();
        }
        if (kind == 0 && L.a0 == 0.0) {  // STUDY hca3-1209 core leaf
            t.core.push_back(static_cast<int>(t.leaves.size()));
            t.core_r = std::max(t.core_r, L.a1);
        } else if (kind == 0) {
            t.rmin = std::min(t.rmin, L.a0);
            t.rmax = std::max(t.rmax, L.a1);
        }
        t.leaves.push_back(L);
    }
    std::fclose(f);
    {
        const char *rk = std::getenv("MW_HCA2_RETILE");
        const char *te = std::getenv("MW_HCA2_TRUNC");
        const int k = rk && *rk ? std::atoi(rk) : 1;
        const double eps = te && *te ? std::atof(te) : 1e-13;
        if (k > 1 || (te && *te)) retile(t.leaves, t.coef, k, eps);
    }
    {  // STUDY hca3-1209: MW_HCA3_NOISE (see scratch/hca3/patch_noise.py)
        const char *ne = std::getenv("MW_HCA3_NOISE");
        const char *nc = std::getenv("MW_HCA3_NOISE_CM");
        if (ne && *ne) {
            const double amp = std::atof(ne) * (nc && *nc ? std::atof(nc) : 1.0);
            const char *ns = std::getenv("MW_HCA3_NOISE_SEED");
            unsigned long long st = 0x9E3779B97F4A7C15ULL * (ns && *ns ? std::strtoull(ns, nullptr, 10) + 1 : 1);
            for (size_t i = 0; i < t.leaves.size(); i++)
                for (int q = 0; q < 4; q++) {
                    st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                    const double ph = 2.0 * M_PI * static_cast<double>(st >> 11) / 9007199254740992.0;
                    t.coef[t.leaves[i].off + 2 * q] += amp * std::cos(ph);
                    t.coef[t.leaves[i].off + 2 * q + 1] += amp * std::sin(ph);
                }
            std::fprintf(stderr, "HCA3 NOISE: %g x cm %g added to every leaf's constant term (family %d)\n",
                         std::atof(ne), nc && *nc ? std::atof(nc) : 1.0, t.fam);
        }
    }
    index_kind(t, 0, t.pshell, t.p_base);
    index_kind(t, 1, t.sshell, t.s_base);
    for (Leaf &L : t.leaves)
        if (L.pa < 0) L.pa = -1 - L.pa;
    // the vector may have moved while growing: nothing holds a pointer yet
    t.path = path_from_env();
    {
        const char *am = std::getenv("MW_HCA3_ALLMISS");
        t.allmiss = am && *am && *am != '0';
        if (t.allmiss) std::fprintf(stderr, "HCA3 REF-X: every family %d read goes to the exact evaluator\n", t.fam);
    }
    const char *mr = std::getenv("MW_HCA2_MISS_RTOL");
    if (mr && *mr) t.miss_rtol = std::atof(mr);
    t.on = true;
    size_t nodes = 0;
    for (const Leaf &L : t.leaves) nodes += static_cast<size_t>((L.pa + 1) * (L.pb + 1));
    if (!t.core.empty()) std::fprintf(stderr, "HCA3: %zu core leaves, R1 in [0, %.4g]\n", t.core.size(), t.core_r);
    std::fprintf(stderr, "HCA2: %s loaded: %zu leaves, %zu nodes, %.1f KB coef, %zu polar + %zu slab shells, %zu cells, path %s\n", p,
                 t.leaves.size(), nodes, t.coef.size() * 8.0 / 1024.0, t.pshell.size(), t.sshell.size(), t.cells.size(),
                 t.path == P_AVX2 ? "avx2" : t.path == P_SSE2 ? "sse2" : "scalar");
}

inline bool stats_on() {
    static const bool on = [] {
        const char *e = std::getenv("MW_HCA2_STATS");
        return e && *e && *e != '0';
    }();
    return on;
}

inline Table &above() {
    static Table *t = [] {
        Table *x = new Table();
        load(*x, "MW_HCA2_ABOVE", 0);
        if (x->on) std::atexit(report);
        return x;
    }();
    return *t;
}
inline Table &below() {
    static Table *t = [] {
        Table *x = new Table();
        load(*x, "MW_HCA2_BELOW", 1);
        if (x->on && !above().on) std::atexit(report);
        return x;
    }();
    return *t;
}

inline Count &count(Table &t) {
    thread_local Count *mine[2] = {nullptr, nullptr};
    const int f = t.fam;
    if (mine[f] == nullptr) {
        mine[f] = new Count();
        std::lock_guard<std::mutex> lk(t.mu_counts);
        t.counts.push_back(mine[f]);
    }
    return *mine[f];
}

// The engine's medium, for the exact evaluator a miss takes. Every caller
// passes the same values within a run (one frequency, one soil); the first
// call prints them, so a run's k can be checked against the atlas's.
inline void set_params(Table &t, cd eps_t, double k2, double omega, double mu) {
    if (!t.on) return;
    if (t.params.load(std::memory_order_acquire)) {
        if (eps_t != t.eps_t || k2 != t.k2) {
            static std::atomic<int> warned{0};
            if (warned.fetch_add(1) == 0)
                std::fprintf(stderr, "HCA2 WARNING: family %d asked at eps %.17g%+.17gj k %.17g after %.17g%+.17gj k %.17g\n",
                             t.fam, eps_t.real(), eps_t.imag(), k2, t.eps_t.real(), t.eps_t.imag(), t.k2);
        }
        return;
    }
    static std::mutex m;
    std::lock_guard<std::mutex> lk(m);
    if (t.params.load()) return;
    t.eps_t = eps_t;
    t.k2 = k2;
    t.omega = omega;
    t.mu = mu;
    t.params.store(true, std::memory_order_release);
    std::fprintf(stderr, "HCA2 params family %d: eps %.17g %.17g k2 %.17g omega %.17g mu %.17g\n", t.fam, eps_t.real(),
                 eps_t.imag(), k2, omega, mu);
}

// ---- the leaf's tensor sum, three paths ------------------------------------


// out[8] = sum_i Ta[i] sum_j Tb[j] c[i][j][0..8)
inline void sum_scalar(const double *c, int na, int nb, const double *Ta, const double *Tb, double *out) {
    double acc[8] = {};
    for (int i = 0; i < na; i++) {
        double row[8] = {};
        const double *ci = c + static_cast<size_t>(i) * nb * 8;
        for (int j = 0; j < nb; j++)
            for (int q = 0; q < 8; q++) row[q] += ci[j * 8 + q] * Tb[j];
        for (int q = 0; q < 8; q++) acc[q] += row[q] * Ta[i];
    }
    for (int q = 0; q < 8; q++) out[q] = acc[q];
}

#if defined(__SSE2__) || defined(_M_X64)
inline void sum_sse2(const double *c, int na, int nb, const double *Ta, const double *Tb, double *out) {
    __m128d a0 = _mm_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
    for (int i = 0; i < na; i++) {
        __m128d r0 = _mm_setzero_pd(), r1 = r0, r2 = r0, r3 = r0;
        const double *ci = c + static_cast<size_t>(i) * nb * 8;
        for (int j = 0; j < nb; j++) {
            const __m128d w = _mm_set1_pd(Tb[j]);
            const double *cj = ci + j * 8;
            r0 = _mm_add_pd(r0, _mm_mul_pd(w, _mm_loadu_pd(cj)));
            r1 = _mm_add_pd(r1, _mm_mul_pd(w, _mm_loadu_pd(cj + 2)));
            r2 = _mm_add_pd(r2, _mm_mul_pd(w, _mm_loadu_pd(cj + 4)));
            r3 = _mm_add_pd(r3, _mm_mul_pd(w, _mm_loadu_pd(cj + 6)));
        }
        const __m128d wa = _mm_set1_pd(Ta[i]);
        a0 = _mm_add_pd(a0, _mm_mul_pd(wa, r0));
        a1 = _mm_add_pd(a1, _mm_mul_pd(wa, r1));
        a2 = _mm_add_pd(a2, _mm_mul_pd(wa, r2));
        a3 = _mm_add_pd(a3, _mm_mul_pd(wa, r3));
    }
    _mm_storeu_pd(out, a0);
    _mm_storeu_pd(out + 2, a1);
    _mm_storeu_pd(out + 4, a2);
    _mm_storeu_pd(out + 6, a3);
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
// Two 4-lane accumulators per row, the row's j loop unrolled by two into a
// second pair so four FMA chains are in flight.
inline void sum_avx2(const double *c, int na, int nb, const double *Ta, const double *Tb, double *out) {
    __m256d A0 = _mm256_setzero_pd(), A1 = A0;
    for (int i = 0; i < na; i++) {
        __m256d r0 = _mm256_setzero_pd(), r1 = r0, r2 = r0, r3 = r0;
        const double *ci = c + static_cast<size_t>(i) * nb * 8;
        int j = 0;
        for (; j + 1 < nb; j += 2) {
            const __m256d w0 = _mm256_set1_pd(Tb[j]), w1 = _mm256_set1_pd(Tb[j + 1]);
            const double *cj = ci + j * 8;
            r0 = _mm256_fmadd_pd(w0, _mm256_loadu_pd(cj), r0);
            r1 = _mm256_fmadd_pd(w0, _mm256_loadu_pd(cj + 4), r1);
            r2 = _mm256_fmadd_pd(w1, _mm256_loadu_pd(cj + 8), r2);
            r3 = _mm256_fmadd_pd(w1, _mm256_loadu_pd(cj + 12), r3);
        }
        if (j < nb) {
            const __m256d w0 = _mm256_set1_pd(Tb[j]);
            const double *cj = ci + j * 8;
            r0 = _mm256_fmadd_pd(w0, _mm256_loadu_pd(cj), r0);
            r1 = _mm256_fmadd_pd(w0, _mm256_loadu_pd(cj + 4), r1);
        }
        const __m256d wa = _mm256_set1_pd(Ta[i]);
        A0 = _mm256_fmadd_pd(wa, _mm256_add_pd(r0, r2), A0);
        A1 = _mm256_fmadd_pd(wa, _mm256_add_pd(r1, r3), A1);
    }
    _mm256_storeu_pd(out, A0);
    _mm256_storeu_pd(out + 4, A1);
}
#endif

// Both axes' Chebyshev values in one 2-lane recurrence (one dependency
// chain of max(pa, pb) fused steps instead of two of mul + sub).
inline void cheb2(double xa, int pa, double xb, int pb, double *Ta, double *Tb) {
#if defined(__AVX2__) && defined(__FMA__)
    const int p = pa > pb ? pa : pb;
    alignas(16) double T2[2 * (MAXP + 1)];
    __m128d tm2 = _mm_set1_pd(1.0), x = _mm_set_pd(xb, xa);
    __m128d tm1 = x;
    const __m128d x2 = _mm_add_pd(x, x);
    _mm_store_pd(T2, tm2);
    _mm_store_pd(T2 + 2, tm1);
    for (int i = 2; i <= p; i++) {
        const __m128d t = _mm_fmsub_pd(x2, tm1, tm2);
        _mm_store_pd(T2 + 2 * i, t);
        tm2 = tm1;
        tm1 = t;
    }
    for (int i = 0; i <= pa; i++) Ta[i] = T2[2 * i];
    for (int i = 0; i <= pb; i++) Tb[i] = T2[2 * i + 1];
#else
    cheb(xa, pa, Ta);
    cheb(xb, pb, Tb);
#endif
}

#if defined(__AVX2__) && defined(__FMA__)
// Two reads of ONE leaf at once: eight FMA chains in flight instead of four,
// the coefficient loads shared. The single-read kernel is latency-bound
// (about 3 cycles a term against the ports' 1).
inline void sum_avx2_x2(const double *c, int na, int nb, const double *Ta, const double *Tb, const double *Ua,
                        const double *Ub, double *out, double *out2) {
    __m256d A0 = _mm256_setzero_pd(), A1 = A0, B0 = A0, B1 = A0;
    for (int i = 0; i < na; i++) {
        __m256d r0 = _mm256_setzero_pd(), r1 = r0, r2 = r0, r3 = r0;
        __m256d s0 = r0, s1 = r0, s2 = r0, s3 = r0;
        const double *ci = c + static_cast<size_t>(i) * nb * 8;
        int j = 0;
        for (; j + 1 < nb; j += 2) {
            const double *cj = ci + j * 8;
            const __m256d c0 = _mm256_loadu_pd(cj), c1 = _mm256_loadu_pd(cj + 4);
            const __m256d c2 = _mm256_loadu_pd(cj + 8), c3 = _mm256_loadu_pd(cj + 12);
            const __m256d w0 = _mm256_set1_pd(Tb[j]), w1 = _mm256_set1_pd(Tb[j + 1]);
            const __m256d v0 = _mm256_set1_pd(Ub[j]), v1 = _mm256_set1_pd(Ub[j + 1]);
            r0 = _mm256_fmadd_pd(w0, c0, r0);
            r1 = _mm256_fmadd_pd(w0, c1, r1);
            r2 = _mm256_fmadd_pd(w1, c2, r2);
            r3 = _mm256_fmadd_pd(w1, c3, r3);
            s0 = _mm256_fmadd_pd(v0, c0, s0);
            s1 = _mm256_fmadd_pd(v0, c1, s1);
            s2 = _mm256_fmadd_pd(v1, c2, s2);
            s3 = _mm256_fmadd_pd(v1, c3, s3);
        }
        if (j < nb) {
            const double *cj = ci + j * 8;
            const __m256d c0 = _mm256_loadu_pd(cj), c1 = _mm256_loadu_pd(cj + 4);
            const __m256d w0 = _mm256_set1_pd(Tb[j]), v0 = _mm256_set1_pd(Ub[j]);
            r0 = _mm256_fmadd_pd(w0, c0, r0);
            r1 = _mm256_fmadd_pd(w0, c1, r1);
            s0 = _mm256_fmadd_pd(v0, c0, s0);
            s1 = _mm256_fmadd_pd(v0, c1, s1);
        }
        const __m256d wa = _mm256_set1_pd(Ta[i]), va = _mm256_set1_pd(Ua[i]);
        A0 = _mm256_fmadd_pd(wa, _mm256_add_pd(r0, r2), A0);
        A1 = _mm256_fmadd_pd(wa, _mm256_add_pd(r1, r3), A1);
        B0 = _mm256_fmadd_pd(va, _mm256_add_pd(s0, s2), B0);
        B1 = _mm256_fmadd_pd(va, _mm256_add_pd(s1, s3), B1);
    }
    _mm256_storeu_pd(out, A0);
    _mm256_storeu_pd(out + 4, A1);
    _mm256_storeu_pd(out2, B0);
    _mm256_storeu_pd(out2 + 4, B1);
}
#endif

inline void leaf_cheb(const Table &t, const Leaf &L, double a, double b, double *Ta, double *Tb) {
    if (t.path == P_AVX2)
        cheb2((a - L.ca) * L.sa, L.pa, (b - L.cb) * L.sb, L.pb, Ta, Tb);
    else {
        cheb((a - L.ca) * L.sa, L.pa, Ta);
        cheb((b - L.cb) * L.sb, L.pb, Tb);
    }
}

inline void leaf_sum(const Table &t, const Leaf &L, double a, double b, double *out) {
    double Ta[MAXP + 1], Tb[MAXP + 1];
    if (t.path == P_AVX2)
        cheb2((a - L.ca) * L.sa, L.pa, (b - L.cb) * L.sb, L.pb, Ta, Tb);
    else {
        cheb((a - L.ca) * L.sa, L.pa, Ta);
        cheb((b - L.cb) * L.sb, L.pb, Tb);
    }
    const double *c = t.coef.data() + L.off;
    switch (t.path) {
#if defined(__AVX2__) && defined(__FMA__)
        case P_AVX2:
            sum_avx2(c, L.pa + 1, L.pb + 1, Ta, Tb, out);
            return;
#endif
#if defined(__SSE2__) || defined(_M_X64)
        case P_SSE2:
            sum_sse2(c, L.pa + 1, L.pb + 1, Ta, Tb, out);
            return;
#endif
        default:
            sum_scalar(c, L.pa + 1, L.pb + 1, Ta, Tb, out);
    }
}

// ---- location ---------------------------------------------------------------

inline const Leaf *in_core(const Table &t, double a, double b) {  // STUDY hca3-1209
    for (int id : t.core) {
        const Leaf &L = t.leaves[id];
        if (a <= L.a1 && b >= L.b0 && b <= L.b1) return &L;
    }
    return nullptr;
}

inline const Leaf *in_shell(const Table &t, const std::vector<Shell> &sh, int s, double a, double b) {
    if (s < 0 || s >= static_cast<int>(sh.size())) return nullptr;
    const Shell &S = sh[s];
    if (!S.used) return nullptr;
    int i = static_cast<int>((a - S.a_lo) * S.ia), j = static_cast<int>((b - S.b_lo) * S.ib);
    i = i < 0 ? 0 : (i >= S.na ? S.na - 1 : i);
    j = j < 0 ? 0 : (j >= S.nb ? S.nb - 1 : j);
    const Cell &C = t.cells[S.cell0 + static_cast<size_t>(i) * S.nb + j];
    for (int c = 0; c < MAXC && C.c[c] >= 0; c++) {
        const Leaf &L = t.leaves[C.c[c]];
        if (a >= L.a0 && a <= L.a1 && b >= L.b0 && b <= L.b1) return &L;
    }
    return nullptr;
}

// The leaf holding (rho, hh) and its coordinates (a, b), or nullptr.
inline const Leaf *locate(const Table &t, double rho, double hh, double &a, double &b, double &r1) {
    r1 = std::sqrt(rho * rho + hh * hh);
    if (t.allmiss) return nullptr;  // STUDY hca3-1209 REF-X
    const bool slab = t.split && r1 > 1.2;
    if (!slab) {
        double th = std::atan2(hh, rho);
        if (th < 0.0) th = 0.0;
        if (th > 0.5 * M_PI) th = 0.5 * M_PI;
        a = r1;
        b = th;
        if (!t.core.empty() && r1 < t.p_base) return in_core(t, a, b);  // STUDY hca3-1209
        if (!(r1 > 0.0) || t.pshell.empty()) return nullptr;
        const int s = shell_of(r1, t.p_base);
        const Leaf *L = in_shell(t, t.pshell, s, a, b);
        if (!L) L = in_shell(t, t.pshell, s - 1, a, b);
        if (!L) L = in_shell(t, t.pshell, s + 1, a, b);
        return L;
    }
    if (!(rho > 0.0) || t.sshell.empty()) return nullptr;
    a = std::log(rho);
    b = hh;
    const int s = shell_of(rho, t.s_base);
    const Leaf *L = in_shell(t, t.sshell, s, a, b);
    if (!L) L = in_shell(t, t.sshell, s - 1, a, b);
    if (!L) L = in_shell(t, t.sshell, s + 1, a, b);
    return L;
}

// As `locate`, with the caller's R1 and (clamped) theta already formed.
inline const Leaf *locate_rt(const Table &t, double rho, double hh, double r1, double th, double &a, double &b) {
    if (t.allmiss) return nullptr;  // STUDY hca3-1209 REF-X
    const bool slab = t.split && r1 > 1.2;
    if (!slab) {
        a = r1;
        b = th < 0.0 ? 0.0 : (th > 0.5 * M_PI ? 0.5 * M_PI : th);
        if (!t.core.empty() && r1 < t.p_base) return in_core(t, a, b);  // STUDY hca3-1209
        if (!(r1 > 0.0) || t.pshell.empty()) return nullptr;
        const int s = shell_of(r1, t.p_base);
        const Leaf *L = in_shell(t, t.pshell, s, a, b);
        if (!L) L = in_shell(t, t.pshell, s - 1, a, b);
        if (!L) L = in_shell(t, t.pshell, s + 1, a, b);
        return L;
    }
    if (!(rho > 0.0) || t.sshell.empty()) return nullptr;
    a = std::log(rho);
    b = hh;
    const int s = shell_of(rho, t.s_base);
    const Leaf *L = in_shell(t, t.sshell, s, a, b);
    if (!L) L = in_shell(t, t.sshell, s - 1, a, b);
    if (!L) L = in_shell(t, t.sshell, s + 1, a, b);
    return L;
}

// ---- the exact evaluators a miss takes ----------------------------------------

#ifndef HCA2_NO_EXACT
inline void exact_above(const Table &t, double rho, double hh, cd surf[4]) {
    const double r1 = std::sqrt(rho * rho + hh * hh);
    const double k2 = t.k2, k2s = k2 * k2;
    const cd k1s = k2s * t.eps_t;
    const cd c1 = cd(0.0, -1.0) * t.omega * t.mu / (4.0 * M_PI * k2s);
    if (r1 == 0.0) {
        const cd c2 = (k1s - k2s) / (k1s + k2s);
        const cd c3 = k2s * (k1s - k2s) / ((k1s + k2s) * (k1s + k2s));
        const double q2 = 0.5;
        surf[0] = cd(0.0, 0.0);
        surf[1] = c1 * c3 * k1s;
        surf[2] = c1 * k2s * (c2 - c3 + c3 * q2);
        surf[3] = -c1 * k2s * (c2 - c3 * q2);
        return;
    }
    cd six[6];
    somm_core::six_integrals(t.eps_t, k2, rho, hh, t.miss_rtol, 0, six);
    const cd phase = r1 * std::exp(cd(0.0, k2 * r1));
    const cd cp = c1 * phase;
    surf[0] = cp * k1s * six[2];
    surf[1] = cp * k1s * (six[1] + k2s * six[4]);
    surf[2] = cp * k2s * (six[0] + six[5]);
    surf[3] = -cp * k2s * (six[3] + six[5]);
}

inline void exact_below(const Table &t, double rho, double hh, cd surf[4]) {
    const double r1 = std::sqrt(rho * rho + hh * hh);
    const double th = std::atan2(hh, rho);
    cd out[4];
    somm_below::iv_surfaces(t.eps_t, t.k2, t.omega, t.mu, &r1, &th, 1, out, 0);
    for (int q = 0; q < 4; q++) surf[q] = out[q];
}

#else
inline void exact_above(const Table &, double, double, cd *) { std::abort(); }
inline void exact_below(const Table &, double, double, cd *) { std::abort(); }
#endif

inline void miss(Table &t, double rho, double hh, double r1, cd surf[4]) {
    Count &C = count(t);
    C.miss++;
    if (r1 < t.rmin) C.miss_small++;
    {
        static std::atomic<int> logged{0};
        static const int nlog = [] { const char *e = std::getenv("MW_HCA2_MISSLOG"); return e ? std::atoi(e) : 0; }();
        if (nlog && logged.fetch_add(1) < nlog)
            std::fprintf(stderr, "HCA2MISS fam %d rho %.6e h %.6e r1 %.6e theta %.6f\n", t.fam, rho, hh, r1, std::atan2(hh, rho));
    }
    if (!t.params.load(std::memory_order_acquire)) {
        std::fprintf(stderr, "HCA2: a family %d miss before the medium was set\n", t.fam);
        std::abort();
    }
    if (t.fam == 0)
        exact_above(t, rho, hh, surf);
    else
        exact_below(t, rho, hh, surf);
}

// ---- entry points ---------------------------------------------------------------

// One read: the four surfaces at (rho, hh).
inline void eval1(Table &t, double rho, double hh, cd surf[4]) {
    double a, b, r1;
    const Leaf *L = locate(t, rho, hh, a, b, r1);
    if (L == nullptr) {
        miss(t, rho, hh, r1, surf);
        return;
    }
    alignas(32) double o[8];
    leaf_sum(t, *L, a, b, o);
    for (int q = 0; q < 4; q++) surf[q] = cd(o[2 * q], o[2 * q + 1]);
    if (stats_on()) count(t).hit++;
}

// n reads, structure of arrays out: sre[q * ld + i], sim[q * ld + i].
inline void eval_soa(Table &t, int n, const double *rho, const double *hh, double *sre, double *sim, int ld) {
    unsigned long long hits = 0;
    for (int i = 0; i < n; i++) {
        double a, b, r1;
        const Leaf *L = locate(t, rho[i], hh[i], a, b, r1);
        if (L == nullptr) {
            cd s[4];
            miss(t, rho[i], hh[i], r1, s);
            for (int q = 0; q < 4; q++) {
                sre[q * ld + i] = s[q].real();
                sim[q * ld + i] = s[q].imag();
            }
            continue;
        }
        alignas(32) double o[8];
        leaf_sum(t, *L, a, b, o);
        for (int q = 0; q < 4; q++) {
            sre[q * ld + i] = o[2 * q];
            sim[q * ld + i] = o[2 * q + 1];
        }
        hits++;
    }
    if (stats_on()) {
        Count &C = count(t);
        C.hit += hits;
        C.batch++;
    }
}

// As `eval_soa`, the caller's R1 and theta reused (the lanes' geometry stage
// has them): saves the root and the atan2 a read would take.
inline void eval_soa_rt(Table &t, int n, const double *rho, const double *hh, const double *r1, const double *th,
                        double *sre, double *sim, int ld) {
    unsigned long long hits = 0;
    constexpr int NB = 64;
    const Leaf *Ls[NB];
    double A[NB], Bv[NB];
    for (int i0 = 0; i0 < n; i0 += NB) {
        const int m = n - i0 < NB ? n - i0 : NB;
        // stage 1: every read's leaf (misses served here, exactly)
        for (int k = 0; k < m; k++) {
            const int i = i0 + k;
            Ls[k] = locate_rt(t, rho[i], hh[i], r1[i], th[i], A[k], Bv[k]);
            if (Ls[k] == nullptr) {
                cd s[4];
                miss(t, rho[i], hh[i], r1[i], s);
                for (int q = 0; q < 4; q++) {
                    sre[q * ld + i] = s[q].real();
                    sim[q * ld + i] = s[q].imag();
                }
            }
        }
        // stage 2: the sums, two reads of one leaf together where they come so
        int k = 0;
        while (k < m) {
            if (Ls[k] == nullptr) {
                k++;
                continue;
            }
            alignas(32) double o[8], o2[8];
            const Leaf &L = *Ls[k];
#if defined(__AVX2__) && defined(__FMA__)
            if (t.path == P_AVX2 && k + 1 < m && Ls[k + 1] == Ls[k]) {
                double Ta[MAXP + 1], Tb[MAXP + 1], Ua[MAXP + 1], Ub[MAXP + 1];
                leaf_cheb(t, L, A[k], Bv[k], Ta, Tb);
                leaf_cheb(t, L, A[k + 1], Bv[k + 1], Ua, Ub);
                sum_avx2_x2(t.coef.data() + L.off, L.pa + 1, L.pb + 1, Ta, Tb, Ua, Ub, o, o2);
                for (int q = 0; q < 4; q++) {
                    sre[q * ld + i0 + k] = o[2 * q];
                    sim[q * ld + i0 + k] = o[2 * q + 1];
                    sre[q * ld + i0 + k + 1] = o2[2 * q];
                    sim[q * ld + i0 + k + 1] = o2[2 * q + 1];
                }
                hits += 2;
                k += 2;
                continue;
            }
#endif
            leaf_sum(t, L, A[k], Bv[k], o);
            for (int q = 0; q < 4; q++) {
                sre[q * ld + i0 + k] = o[2 * q];
                sim[q * ld + i0 + k] = o[2 * q + 1];
            }
            hits++;
            k++;
        }
    }
    if (stats_on()) {
        Count &C = count(t);
        C.hit += hits;
        C.batch++;
    }
}

inline void report() {
    for (int f = 0; f < 2; f++) {
        Table &t = f == 0 ? above() : below();
        if (!t.on) continue;
        Count s;
        for (Count *c : t.counts) {
            s.hit += c->hit;
            s.miss += c->miss;
            s.miss_small += c->miss_small;
            s.batch += c->batch;
        }
        std::fprintf(stderr, "HCA2 %s: hit %llu (counted only with MW_HCA2_STATS=1) miss %llu (R1 < table min %llu) batches %llu\n",
                     f == 0 ? "above" : "below", s.hit, s.miss, s.miss_small, s.batch);
    }
}

// ---- study phase timers (MW_HCA2_PROF=1): wall ms per named scope, any thread
struct ProfTab {
    std::mutex m;
    std::vector<std::pair<const char *, double>> v;
    std::vector<long> n;
};
inline ProfTab &prof_tab() {
    static ProfTab *t = new ProfTab();
    return *t;
}
inline bool prof_on() {
    static const bool on = [] {
        const char *e = std::getenv("MW_HCA2_PROF");
        const bool o = e && *e && *e != '0';
        if (o)
            std::atexit([] {
                ProfTab &t = prof_tab();
                for (size_t i = 0; i < t.v.size(); i++)
                    std::fprintf(stderr, "hca2prof %-22s n=%5ld wall_ms=%10.1f\n", t.v[i].first, t.n[i], t.v[i].second);
            });
        return o;
    }();
    return on;
}
struct Prof {
    const char *name;
    std::chrono::steady_clock::time_point t0;
    bool on;
    explicit Prof(const char *nm) : name(nm), on(prof_on()) {
        if (on) t0 = std::chrono::steady_clock::now();
    }
    ~Prof() {
        if (!on) return;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ProfTab &t = prof_tab();
        std::lock_guard<std::mutex> lk(t.m);
        for (size_t i = 0; i < t.v.size(); i++)
            if (!std::strcmp(t.v[i].first, name)) {
                t.v[i].second += ms;
                t.n[i]++;
                return;
            }
        t.v.push_back({name, ms});
        t.n.push_back(1);
    }
};

// ---- the study's switches into the shipped code ---------------------------

inline bool above_on() { return above().on; }
inline bool below_on() { return below().on; }

}  // namespace hca2
