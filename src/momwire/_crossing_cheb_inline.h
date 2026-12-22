// The crossing table of the opt-in feature `crossing_cheb`: the six designed
// transmitted kernels {U, V, W, dzW, dzpV, dzpW} at a row (rho_eff, z, z'),
// z >= 0 >= z', read from one table a fill builds, where the shipped route
// evaluates each distinct row through the column twin or a sheet. Included
// into `_near_interface_eval.cpp`'s anonymous namespace after `twin_call`, so
// every table node is the column twin's own value.
//
// Technique (public sources only): take out the part that is singular as
// R -> 0, divide out the above-ground ray, and interpolate the smooth rest on
// boxes whose size grows with their distance from the singular point --
// quasi-static extraction, then interpolation by region with one ray's phase
// divided out (G. J. Burke, LLNL-TR-490316, 2011), on a grid in the spirit of
// the Sommerfeld interpolation grid of the NEC-2 theory manual (Burke and
// Poggio, 1981). Everything else is momwire's own.
//
// What is subtracted, S (`singular`), is the first two orders of the
// large-lambda expansion of the six spectral factors
// (`_near_interface._core`), with gamma ~ lambda - k^2 / (2 lambda):
//
//   leading:  U 1/R, V A/R, W C L, dzW -C/R, dzpV -A (2 s^2 - rho^2)/R^5,
//             dzpW C/R;
//   next:     U, V (times A), dzW (times -C) and dzpW (times C) gain tau L;
//             dzpV gains -A (tau s/R^3 + c3/R),
//
// where s = z - z', R = hypot(rho, s), L = -ln(s + R) (the 1/lambda moment,
// up to a constant that cancels between build and read), A = 2/(km^2+kp^2),
// C = (km^2-kp^2)/(km^2+kp^2), tau = (kp^2 z - km^2 z')/2 (the exponent's
// 1/lambda term) and c3 = tau^2/2 + kp^2 km^2/(kp^2+km^2) - (kp^2+km^2)/2
// (dzpV's lambda^0 bracket). These forms are momwire's own expansion (they
// were first written for the retired `crossing_table`, momwire#1860 L5 and
// #1878). So f - S is bounded as R -> 0 and smooth elsewhere; it is stored
// times e^{+j k_p R}.
//
// Layout, with M = max(rho_eff, z, d) and d = -z': shell l >= 1 holds
// M in (R0 2^(l-1), R0 2^l], over [0, min(R0 2^l, extent)] on each axis, cut
// into a uniform grid of boxes of side at most min(R0 2^l / M_DIV, cap). A
// box is then at most 2 / M_DIV of its distance from R = 0 across, so one
// polynomial degree reaches the same relative accuracy in every shell (the
// remainder is analytic over an ellipse whose size relative to the box does
// not shrink with the shell). In each box, tensor Chebyshev-Lobatto
// interpolation of degree (P, P, PD), barycentric. M <= R0 (around a crossing
// node, where f - S is bounded but not smooth in (rho, z, d)) and anything
// outside the extents go to the column twin, exactly.
#pragma once

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace xcheb {

// The corner zone (metres): a row with M <= R0 is the column twin's. Zin on
// the invented 32-radial deck moved by under 1e-15 relative between R0 = 0.08,
// 0.02, 0.01 and 0.005 m; 0.02 m keeps the twin's share to ~2.4k rows a fill
// there.
constexpr double R0 = 0.02;
// Boxes across a shell's outer radius, and the interpolation degree in
// (rho, z) and in d. At (8, 4, 4) the kernels' worst key-scaled error over
// 113k sampled rows of that deck was 6.9e-9 and Zin moved 4.7e-10; the depth
// degree binds (PD = 3: 8.1e-8).
constexpr int M_DIV = 8;
constexpr int P = 4, PD = 4;
// Far from R = 0 the remainder varies on the soil's length scale, |k_m|
// growing as sqrt(omega mu sigma) on a conducting soil, so a box side is
// capped in units of 1 / |k_m|: C_CAP across (rho, z) (0.48 m at 7 MHz over
// eps_r 13, 5 mS/m, where 0.5 m was measured), and C_CAP_D in depth, which
// carries the soil's e^{-j k_m d} with nothing divided out. A degree-4
// Chebyshev interpolant of e^{j kappa x} over kappa h = 0.15 errs by about
// 2 (kappa h / 4)^5 / 5! ~ 1e-9. Measured, |dZin|/|Zin| with the depth cap at
// 0.3 -> 0.15: buried legs diving to 1.5 m at 14 MHz 3.3e-9 -> 6.0e-10,
// a 0.5 S/m soil 7.6e-10 -> 1.0e-11; and the (rho, z) cap 0.3 -> 1.0 moved a
// 16-radial field from 2.8e-10 to 6.0e-9.
constexpr double C_CAP = 0.3, C_CAP_D = 0.15;
// What a table may hold before its fill declines it (the shipped route fills
// the deck): boxes over the extents (the index is 4 bytes a box: 32 MB), boxes
// built (12 KB each, 125 nodes x six complex keys: 384 MB) and rows handed to
// the column twin (~100 bytes each). At 7 MHz a 32-radial field over 5 mS/m
// builds ~300 boxes and a 16-radial one over 0.5 S/m ~15,000; a sea-water
// ground (5 S/m, boxes of 1.8 cm) declines.
constexpr size_t MAX_BOXES = size_t(1) << 23;
constexpr size_t MAX_BUILT = 32768;
constexpr size_t MAX_TWIN_ROWS = size_t(1) << 22;

constexpr int NR = P + 1, ND = PD + 1, NPER = NR * NR * ND;
constexpr int NDBL = 2 * N_KEYS;  // a node's six values, (re, im) each

// Out of line, so the node loop is not vectorised into a libmvec call that
// the sse2 static executable does not link.
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
double node_cos(double x) {
    return std::cos(x);
}

// Chebyshev-Lobatto nodes on [0, 1] and their barycentric weights.
struct Cheb1 {
    int n = 0;
    double x[NR > ND ? NR : ND], w[NR > ND ? NR : ND];
    explicit Cheb1(int p) : n(p + 1) {
        for (int i = 0; i <= p; i++) {
            x[i] = 0.5 * (1.0 - node_cos(M_PI * i / p));
            w[i] = (i % 2 ? -1.0 : 1.0) * ((i == 0 || i == p) ? 0.5 : 1.0);
        }
    }
    // The Lagrange basis at t in [0, 1].
    void basis(double t, double *l) const {
        double s = 0.0;
        for (int i = 0; i < n; i++) {
            const double d = t - x[i];
            if (d == 0.0) {
                for (int j = 0; j < n; j++) l[j] = j == i ? 1.0 : 0.0;
                return;
            }
            l[i] = w[i] / d;
            s += l[i];
        }
        const double inv = 1.0 / s;
        for (int i = 0; i < n; i++) l[i] *= inv;
    }
};

// sum_{a,b,c} lr[a] lz[b] ld[c] v[(a NR + b) ND + c][0..12) into g[12]: the
// box's NPER nodes, twelve doubles each. AVX2: three 4-lane FMAs a node;
// SSE2: six 2-lane products and sums; otherwise scalar, in the SSE2 copy's
// order (so the two agree to the bit).
inline void contract(const double *v, const double *lr, const double *lz, const double *ld, double *g) {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    __m256d g0 = _mm256_setzero_pd(), g1 = _mm256_setzero_pd(), g2 = _mm256_setzero_pd();
    for (int a = 0; a < NR; a++)
        for (int b = 0; b < NR; b++) {
            const double *row = v + (static_cast<size_t>(a) * NR + b) * ND * NDBL;
            __m256d h0 = _mm256_setzero_pd(), h1 = _mm256_setzero_pd(), h2 = _mm256_setzero_pd();
            for (int c = 0; c < ND; c++) {
                const __m256d w = _mm256_set1_pd(ld[c]);
                const double *r = row + c * NDBL;
                h0 = _mm256_fmadd_pd(w, _mm256_loadu_pd(r), h0);
                h1 = _mm256_fmadd_pd(w, _mm256_loadu_pd(r + 4), h1);
                h2 = _mm256_fmadd_pd(w, _mm256_loadu_pd(r + 8), h2);
            }
            const __m256d w2 = _mm256_set1_pd(lr[a] * lz[b]);
            g0 = _mm256_fmadd_pd(w2, h0, g0);
            g1 = _mm256_fmadd_pd(w2, h1, g1);
            g2 = _mm256_fmadd_pd(w2, h2, g2);
        }
    _mm256_storeu_pd(g, g0);
    _mm256_storeu_pd(g + 4, g1);
    _mm256_storeu_pd(g + 8, g2);
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
    __m128d gg[6];
    for (int q = 0; q < 6; q++) gg[q] = _mm_setzero_pd();
    for (int a = 0; a < NR; a++)
        for (int b = 0; b < NR; b++) {
            const double *row = v + (static_cast<size_t>(a) * NR + b) * ND * NDBL;
            __m128d hh[6];
            for (int q = 0; q < 6; q++) hh[q] = _mm_setzero_pd();
            for (int c = 0; c < ND; c++) {
                const __m128d w = _mm_set1_pd(ld[c]);
                const double *r = row + c * NDBL;
                for (int q = 0; q < 6; q++) hh[q] = _mm_add_pd(hh[q], _mm_mul_pd(w, _mm_loadu_pd(r + 2 * q)));
            }
            const __m128d w2 = _mm_set1_pd(lr[a] * lz[b]);
            for (int q = 0; q < 6; q++) gg[q] = _mm_add_pd(gg[q], _mm_mul_pd(w2, hh[q]));
        }
    for (int q = 0; q < 6; q++) _mm_storeu_pd(g + 2 * q, gg[q]);
#else
    for (int q = 0; q < NDBL; q++) g[q] = 0.0;
    for (int a = 0; a < NR; a++)
        for (int b = 0; b < NR; b++) {
            const double *row = v + (static_cast<size_t>(a) * NR + b) * ND * NDBL;
            double h[NDBL] = {};
            for (int c = 0; c < ND; c++) {
                const double *r = row + c * NDBL;
                for (int q = 0; q < NDBL; q++) h[q] = h[q] + ld[c] * r[q];
            }
            const double w2 = lr[a] * lz[b];
            for (int q = 0; q < NDBL; q++) g[q] = g[q] + w2 * h[q];
        }
#endif
}

// `contract` cut at its own inner loop, for a caller that holds the depth
// sums: `contract_depth` stores h(a, b) = sum_c ld[c] v[(a NR + b) ND + c]
// for the NR NR (a, b), and `contract_rz` sums lr[a] lz[b] h(a, b) into g.
// Each is `contract`'s own loop, the same operations on the same operands in
// the same order, so the pair gives `contract`'s bits: h is exactly the
// register `contract` forms, and a double stored and loaded is unchanged.
inline void contract_depth(const double *v, const double *ld, double *h) {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    for (int ab = 0; ab < NR * NR; ab++) {
        const double *row = v + static_cast<size_t>(ab) * ND * NDBL;
        __m256d h0 = _mm256_setzero_pd(), h1 = _mm256_setzero_pd(), h2 = _mm256_setzero_pd();
        for (int c = 0; c < ND; c++) {
            const __m256d w = _mm256_set1_pd(ld[c]);
            const double *r = row + c * NDBL;
            h0 = _mm256_fmadd_pd(w, _mm256_loadu_pd(r), h0);
            h1 = _mm256_fmadd_pd(w, _mm256_loadu_pd(r + 4), h1);
            h2 = _mm256_fmadd_pd(w, _mm256_loadu_pd(r + 8), h2);
        }
        double *o = h + static_cast<size_t>(ab) * NDBL;
        _mm256_storeu_pd(o, h0);
        _mm256_storeu_pd(o + 4, h1);
        _mm256_storeu_pd(o + 8, h2);
    }
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
    for (int ab = 0; ab < NR * NR; ab++) {
        const double *row = v + static_cast<size_t>(ab) * ND * NDBL;
        __m128d hh[6];
        for (int q = 0; q < 6; q++) hh[q] = _mm_setzero_pd();
        for (int c = 0; c < ND; c++) {
            const __m128d w = _mm_set1_pd(ld[c]);
            const double *r = row + c * NDBL;
            for (int q = 0; q < 6; q++) hh[q] = _mm_add_pd(hh[q], _mm_mul_pd(w, _mm_loadu_pd(r + 2 * q)));
        }
        double *o = h + static_cast<size_t>(ab) * NDBL;
        for (int q = 0; q < 6; q++) _mm_storeu_pd(o + 2 * q, hh[q]);
    }
#else
    for (int ab = 0; ab < NR * NR; ab++) {
        const double *row = v + static_cast<size_t>(ab) * ND * NDBL;
        double *o = h + static_cast<size_t>(ab) * NDBL;
        for (int q = 0; q < NDBL; q++) o[q] = 0.0;
        for (int c = 0; c < ND; c++) {
            const double *r = row + c * NDBL;
            for (int q = 0; q < NDBL; q++) o[q] = o[q] + ld[c] * r[q];
        }
    }
#endif
}

inline void contract_rz(const double *h, const double *lr, const double *lz, double *g) {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    __m256d g0 = _mm256_setzero_pd(), g1 = _mm256_setzero_pd(), g2 = _mm256_setzero_pd();
    for (int a = 0; a < NR; a++)
        for (int b = 0; b < NR; b++) {
            const double *r = h + static_cast<size_t>(a * NR + b) * NDBL;
            const __m256d w2 = _mm256_set1_pd(lr[a] * lz[b]);
            g0 = _mm256_fmadd_pd(w2, _mm256_loadu_pd(r), g0);
            g1 = _mm256_fmadd_pd(w2, _mm256_loadu_pd(r + 4), g1);
            g2 = _mm256_fmadd_pd(w2, _mm256_loadu_pd(r + 8), g2);
        }
    _mm256_storeu_pd(g, g0);
    _mm256_storeu_pd(g + 4, g1);
    _mm256_storeu_pd(g + 8, g2);
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
    __m128d gg[6];
    for (int q = 0; q < 6; q++) gg[q] = _mm_setzero_pd();
    for (int a = 0; a < NR; a++)
        for (int b = 0; b < NR; b++) {
            const double *r = h + static_cast<size_t>(a * NR + b) * NDBL;
            const __m128d w2 = _mm_set1_pd(lr[a] * lz[b]);
            for (int q = 0; q < 6; q++) gg[q] = _mm_add_pd(gg[q], _mm_mul_pd(w2, _mm_loadu_pd(r + 2 * q)));
        }
    for (int q = 0; q < 6; q++) _mm_storeu_pd(g + 2 * q, gg[q]);
#else
    for (int q = 0; q < NDBL; q++) g[q] = 0.0;
    for (int a = 0; a < NR; a++)
        for (int b = 0; b < NR; b++) {
            const double *r = h + static_cast<size_t>(a * NR + b) * NDBL;
            const double w2 = lr[a] * lz[b];
            for (int q = 0; q < NDBL; q++) g[q] = g[q] + w2 * r[q];
        }
#endif
}

// A thread's depth sums of the boxes it read last (`Table::lookup`): every
// row at one depth z' -- every node of a horizontal buried wire, against
// every test node, in both directions of the crossing -- has the same t[2]
// in a box, so the same h(a, b), which is 100 of `contract`'s 150 FMA
// groups. Direct-mapped on (box, t[2]); keyed by the table's id as well,
// since a table freed and another made at the same address would otherwise
// read the old one's sums. Plain data, zero-initialised (id 0 is no table's),
// so a thread's copy needs no constructor or destructor: the fat
// executables' private copies and MinGW's emulated TLS take it as they take
// any other `thread_local` of this file. Bounded: DEPTH_SLOTS x 2.4 KB a
// thread, whatever the deck.
constexpr int NH = NR * NR * NDBL;  // one box's depth sums, doubles
constexpr int DEPTH_BITS = 6;
constexpr size_t DEPTH_SLOTS = size_t(1) << DEPTH_BITS;
struct DepthSlot {
    uint64_t table, box, t2;
    double h[NH];
};
struct DepthCache {
    DepthSlot slot[DEPTH_SLOTS];
};
inline DepthCache &depth_cache() {
    static thread_local DepthCache c;
    return c;
}
inline std::atomic<uint64_t> &table_ids() {
    static std::atomic<uint64_t> n{1};
    return n;
}

class Table {
  public:
    // `ext`: the fill's extents in (rho_eff, z, d), metres.
    Table(double k_p, cd k_m, const double ext[3])
        : id_(table_ids().fetch_add(1, std::memory_order_relaxed)), k_p_(k_p), k_m_(k_m), cr_(P), cd_(PD) {
        const double cap[3] = {C_CAP / std::abs(k_m), C_CAP / std::abs(k_m), C_CAP_D / std::abs(k_m)};
        double mmax = 0.0;
        for (int a = 0; a < 3; a++) {
            // never empty: an axis of zero extent would divide by zero
            ext_[a] = std::max(ext[a], R0);
            mmax = std::max(mmax, ext_[a]);
        }
        size_t first = 0;
        for (int l = 1;; l++) {
            Level L;
            L.side = std::ldexp(R0, l);
            for (int a = 0; a < 3; a++) {
                const double hh = std::min(L.side / M_DIV, cap[a]);
                const double e = std::min(L.side, ext_[a]);
                L.n[a] = std::max(1, static_cast<int>(std::ceil(e / hh - 1e-9)));
                L.h[a] = e / L.n[a];
            }
            L.first = first;
            first += static_cast<size_t>(L.n[0]) * static_cast<size_t>(L.n[1]) * static_cast<size_t>(L.n[2]);
            lev_.push_back(L);
            if (L.side >= mmax || first > MAX_BOXES) break;
        }
        ok_ = first <= MAX_BOXES;
        if (ok_) slot_.assign(first, -1);
        // `singular`'s per-frequency constants, formed once.
        s_al_ = k_p * k_p;
        const cd be = k_m * k_m, sum = s_al_ + be;
        s_be_ = be;
        s_A_ = 2.0 / sum;
        s_C_ = (be - s_al_) / sum;
        s_c3k_ = s_al_ * be / sum - 0.5 * sum;
    }

    // One id, one set of boxes: a copy that built on its own would key
    // different sums by the same id.
    Table(const Table &) = delete;
    Table &operator=(const Table &) = delete;

    bool ok() const { return ok_; }
    size_t n_boxes() const { return slot_.size(); }
    bool built(size_t b) const { return slot_[b] >= 0; }

    // The box holding (rho, z, d) and the row's coordinates in it, or false
    // for the twin (the corner zone, or outside the extents).
    bool locate(double rho, double z, double d, size_t &box, double t[3]) const {
        if (!(rho <= ext_[0] && z <= ext_[1] && d <= ext_[2])) return false;
        const double m = std::max(rho, std::max(z, d));
        if (!(m > R0)) return false;
        int e;
        std::frexp(m / R0, &e);  // m / R0 in [2^(e-1), 2^e): shell e, or e - 1 at the edge
        int l = std::max(1, e) - 1;
        if (l > 0 && m <= lev_[static_cast<size_t>(l) - 1].side) l--;
        if (l >= static_cast<int>(lev_.size())) return false;
        const Level &L = lev_[static_cast<size_t>(l)];
        const double q[3] = {rho, z, d};
        int ix[3];
        for (int a = 0; a < 3; a++) {
            const double u = q[a] / L.h[a];
            int i = static_cast<int>(u);
            if (i >= L.n[a]) i = L.n[a] - 1;
            ix[a] = i;
            t[a] = u - i;
        }
        box = L.first + (static_cast<size_t>(ix[0]) * L.n[1] + ix[1]) * L.n[2] + ix[2];
        return true;
    }

    // momwire#2338: whether EVERY row (rho, z, d) with lo[a] <= q[a] <= hi[a]
    // on each axis would `locate` into a built box -- a sufficient condition,
    // never a necessary one: false also when the range reaches the corner
    // zone or past the extents (the twin's rows), or covers more than
    // `budget` candidate boxes. The candidates are, on every level a row in
    // the range could take (the level is monotone in M = max(rho, z, d)),
    // the boxes whose index range covers the range clipped to the level's
    // shell -- no coordinate past its side, and one past the inner side
    // when the other two cannot reach it: `locate`'s index is monotone in
    // each coordinate, so no row of the range lands outside them.
    bool range_built(const double lo[3], const double hi[3], size_t budget) const {
        for (int a = 0; a < 3; a++)
            if (!(lo[a] >= 0.0 && lo[a] <= hi[a] && hi[a] <= ext_[a])) return false;
        const double m_lo = std::max(lo[0], std::max(lo[1], lo[2]));
        const double m_hi = std::max(hi[0], std::max(hi[1], hi[2]));
        if (!(m_lo > R0)) return false;
        auto level = [&](double m) {
            int e;
            std::frexp(m / R0, &e);
            int l = std::max(1, e) - 1;
            if (l > 0 && m <= lev_[static_cast<size_t>(l) - 1].side) l--;
            return l;
        };
        const int l0 = level(m_lo), l1 = level(m_hi);
        if (l1 >= static_cast<int>(lev_.size())) return false;
        size_t n_cand = 0;
        for (int pass = 0; pass < 2; pass++)
            for (int l = l0; l <= l1; l++) {
                const Level &L = lev_[static_cast<size_t>(l)];
                // a row on level l has M in (prev, side]: no coordinate past
                // side, and when the other two cannot pass prev, this one does
                const double prev = l == 0 ? R0 : lev_[static_cast<size_t>(l) - 1].side;
                int i0[3], i1[3];
                for (int a = 0; a < 3; a++) {
                    const double top = std::min(hi[a], L.side);
                    const bool alone = hi[(a + 1) % 3] <= prev && hi[(a + 2) % 3] <= prev;
                    const double bot = alone ? std::max(lo[a], prev) : lo[a];
                    if (bot > top) {
                        i0[a] = 1;
                        i1[a] = 0;  // no row of the range on this level
                        continue;
                    }
                    i0[a] = std::min(static_cast<int>(bot / L.h[a]), L.n[a] - 1);
                    i1[a] = std::min(static_cast<int>(top / L.h[a]), L.n[a] - 1);
                }
                if (i0[0] > i1[0] || i0[1] > i1[1] || i0[2] > i1[2]) continue;
                if (pass == 0) {
                    n_cand += static_cast<size_t>(i1[0] - i0[0] + 1) * static_cast<size_t>(i1[1] - i0[1] + 1) *
                              static_cast<size_t>(i1[2] - i0[2] + 1);
                    if (n_cand > budget) return false;
                    continue;
                }
                for (int x = i0[0]; x <= i1[0]; x++)
                    for (int y = i0[1]; y <= i1[1]; y++)
                        for (int z = i0[2]; z <= i1[2]; z++)
                            if (!built(L.first + (static_cast<size_t>(x) * L.n[1] + y) * L.n[2] + z)) return false;
            }
        return true;
    }

    // The point of box b at coordinates t.
    void point(size_t b, const double t[3], double q[3]) const {
        int l, ix[3];
        coords(b, l, ix);
        const Level &L = lev_[static_cast<size_t>(l)];
        for (int a = 0; a < 3; a++) q[a] = (ix[a] + t[a]) * L.h[a];
    }

    // Builds the boxes `need` (ascending, none built) through one twin call:
    // one column per distinct rho node, every (z, z') node of every box on
    // it a member, so the twin's grouping -- which decides a member's bits --
    // is a function of `need` alone. Returns the nodes evaluated.
    size_t build(const Evaluator &ev, const std::vector<size_t> &need) {
        if (need.empty()) return 0;
        const size_t base = vals_.size() / (static_cast<size_t>(NPER) * NDBL);
        std::map<uint64_t, size_t> col_of;
        std::vector<double> rho_c;
        std::vector<std::vector<std::pair<size_t, std::array<double, 2>>>> mem;  // (node slot, (z, z'))
        for (size_t k = 0; k < need.size(); k++) {
            const size_t b = need[k];
            slot_[b] = static_cast<int32_t>(base + k);
            int l, ix[3];
            coords(b, l, ix);
            const Level &L = lev_[static_cast<size_t>(l)];
            for (int a = 0; a < NR; a++) {
                const double rho = (ix[0] + cr_.x[a]) * L.h[0];
                auto it = col_of.find(bits(rho));
                if (it == col_of.end()) {
                    it = col_of.emplace(bits(rho), rho_c.size()).first;
                    rho_c.push_back(rho);
                    mem.emplace_back();
                }
                for (int bb = 0; bb < NR; bb++)
                    for (int c = 0; c < ND; c++) {
                        const double z = (ix[1] + cr_.x[bb]) * L.h[1];
                        const double d = (ix[2] + cd_.x[c]) * L.h[2];
                        const size_t node = (base + k) * NPER + (static_cast<size_t>(a) * NR + bb) * ND + c;
                        mem[it->second].push_back({node, {z, -d}});
                    }
            }
        }
        std::vector<std::ptrdiff_t> off(1, 0);
        std::vector<double> zs, zps;
        std::vector<size_t> nodes;
        for (size_t q = 0; q < rho_c.size(); q++) {
            for (const auto &e : mem[q]) {
                zs.push_back(e.second[0]);
                zps.push_back(e.second[1]);
                nodes.push_back(e.first);
            }
            off.push_back(static_cast<std::ptrdiff_t>(zs.size()));
        }
        std::vector<cd> f(zs.size() * N_KEYS);
        twin_call(ev, rho_c, off, zs, zps, nullptr, f.data());
        vals_.resize((base + need.size()) * NPER * NDBL);
        size_t r = 0;
        for (size_t q = 0; q < rho_c.size(); q++)
            for (std::ptrdiff_t u = off[q]; u < off[q + 1]; u++, r++) {
                cd S[N_KEYS];
                singular(rho_c[q], zs[r], zps[r], S);
                const cd ph = std::exp(cd(0.0, k_p_ * std::hypot(rho_c[q], zs[r] - zps[r])));
                double *dst = &vals_[nodes[r] * NDBL];
                for (int key = 0; key < N_KEYS; key++) {
                    const cd v = (f[r * N_KEYS + key] - S[key]) * ph;
                    dst[2 * key] = v.real();
                    dst[2 * key + 1] = v.imag();
                }
            }
        return zs.size();
    }

    // The row (rho, z, z') of the built box b at coordinates t. `cached`:
    // the depth sums from this thread's `DepthCache`, else `contract` whole
    // (the same bits; a test's reference). Returns whether the sums were
    // the cache's.
    bool lookup(size_t b, const double t[3], double rho, double z, double zp, Six &out, bool cached = true) const {
        double lr[NR], lz[NR];
        cr_.basis(t[0], lr);
        cr_.basis(t[1], lz);
        double g[NDBL];
        const double *v = &vals_[static_cast<size_t>(slot_[b]) * NPER * NDBL];
        bool hit = false;
        if (cached) {
            uint64_t t2;
            std::memcpy(&t2, &t[2], sizeof t2);
            const uint64_t key = (b * 0x9E3779B97F4A7C15ull) ^ (t2 * 0xC2B2AE3D27D4EB4Full);
            DepthSlot &e = depth_cache().slot[key >> (64 - DEPTH_BITS)];
            hit = e.table == id_ && e.box == b && e.t2 == t2;
            if (!hit) {
                double ld[ND];
                cd_.basis(t[2], ld);
                contract_depth(v, ld, e.h);
                e.table = id_;
                e.box = b;
                e.t2 = t2;
            }
            contract_rz(e.h, lr, lz, g);
        } else {
            double ld[ND];
            cd_.basis(t[2], ld);
            contract(v, lr, lz, ld, g);
        }
        cd S[N_KEYS];
        singular(rho, z, zp, S);
        const cd ph = std::polar(1.0, -k_p_ * std::hypot(rho, z - zp));
        for (int q = 0; q < N_KEYS; q++) out[static_cast<size_t>(q)] = cd(g[2 * q], g[2 * q + 1]) * ph + S[q];
        return hit;
    }

  private:
    struct Level {
        double side, h[3];
        int n[3];
        size_t first;
    };

    void coords(size_t b, int &l, int ix[3]) const {
        l = 0;
        while (l + 1 < static_cast<int>(lev_.size()) && b >= lev_[static_cast<size_t>(l) + 1].first) l++;
        const Level &L = lev_[static_cast<size_t>(l)];
        size_t r = b - L.first;
        ix[2] = static_cast<int>(r % static_cast<size_t>(L.n[2]));
        r /= static_cast<size_t>(L.n[2]);
        ix[1] = static_cast<int>(r % static_cast<size_t>(L.n[1]));
        ix[0] = static_cast<int>(r / static_cast<size_t>(L.n[1]));
    }

    // S, the expansion above, with its per-frequency constants formed once:
    // one rounding pattern for build and read.
    void singular(double rho, double z, double zp, cd S[N_KEYS]) const {
        const double s = z - zp;
        const double R = std::hypot(rho, s);
        const double iR = 1.0 / R;
        const double iR3 = iR * iR * iR;
        const double iR5 = iR3 * iR * iR;
        const cd tau = 0.5 * (s_al_ * z - s_be_ * zp);
        const double L = -std::log(s + R);
        const cd c3 = 0.5 * tau * tau + s_c3k_;
        const cd tL = tau * L;
        S[0] = iR + tL;
        S[1] = s_A_ * iR + s_A_ * tL;
        S[2] = s_C_ * L;
        S[3] = -s_C_ * iR - s_C_ * tL;
        S[4] = -s_A_ * (2.0 * s * s - rho * rho) * iR5 - s_A_ * (tau * s * iR3 + c3 * iR);
        S[5] = s_C_ * iR + s_C_ * tL;
    }

    uint64_t id_;  // this table's key in every thread's `DepthCache`
    double k_p_;
    cd k_m_;
    double ext_[3];
    Cheb1 cr_, cd_;
    std::vector<Level> lev_;
    bool ok_ = false;
    std::vector<int32_t> slot_;  // box -> its place in vals_, or -1
    std::vector<double> vals_;   // [place][node][12]
    double s_al_ = 0.0;
    cd s_be_, s_A_, s_C_, s_c3k_;
};

}  // namespace xcheb
