// The same-edge k^2 term in closed form (momwire#2471): the C++ twin of
// `_bspline_same_edge_k2.py`, operation for operation. That module's
// docstring says what the term is, why the grid misses it and how the closed
// form is built; `docs/2027-01-01-bs2-same-edge-k2-2471.md` has the
// derivation and the measurements.
//
// Included by `_bspline_core.cpp` alone. Both the extension and the
// executables reach it through `mw::bspline::same_edge_k2_add`, so a Python
// fill and an executable's add the same doubles.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace same_edge_k2 {

// `K2_MAX_A_OVER_H`, `K2_MIN_H_RATIO`
static constexpr double MAX_A_OVER_H = 4.0;
static constexpr double MIN_H_RATIO = 0.01;
static constexpr int MAX_ND = 4;
static constexpr int N_PHI = 2 * MAX_ND + 1;  // Phi_2 .. Phi_8

// {A_n, B_n}, ascending in x^2; trailing zeros pad (Horner through a zero
// leading coefficient is exact).
struct K2Row {
    double A[5], B[4];
};
static constexpr K2Row K2_REDUCED[7] = {
    {{-1.0 / 3.0, 1.0 / 6.0, 0.0 / 1.0, 0.0 / 1.0, 0.0 / 1.0},
     {1.0 / 2.0, 0.0 / 1.0, 0.0 / 1.0, 0.0 / 1.0}},  // n = 2
    {{-13.0 / 48.0, 1.0 / 24.0, 0.0 / 1.0, 0.0 / 1.0, 0.0 / 1.0},
     {-1.0 / 16.0, 1.0 / 4.0, 0.0 / 1.0, 0.0 / 1.0}},  // n = 3
    {{1.0 / 45.0, -83.0 / 720.0, 1.0 / 120.0, 0.0 / 1.0, 0.0 / 1.0},
     {-1.0 / 16.0, 1.0 / 12.0, 0.0 / 1.0, 0.0 / 1.0}},  // n = 4
    {{113.0 / 5760.0, -97.0 / 2880.0, 1.0 / 720.0, 0.0 / 1.0, 0.0 / 1.0},
     {1.0 / 384.0, -1.0 / 32.0, 1.0 / 48.0, 0.0 / 1.0}},  // n = 5
    {{-1.0 / 1575.0, 593.0 / 67200.0, -253.0 / 33600.0, 1.0 / 5040.0, 0.0 / 1.0},
     {1.0 / 384.0, -1.0 / 96.0, 1.0 / 240.0, 0.0 / 1.0}},  // n = 6
    {{-1873.0 / 3225600.0, 4327.0 / 1612800.0, -551.0 / 403200.0, 1.0 / 40320.0, 0.0 / 1.0},
     {-1.0 / 18432.0, 1.0 / 768.0, -1.0 / 384.0, 1.0 / 1440.0}},  // n = 7
    {{1.0 / 99225.0, -54511.0 / 203212800.0, 20939.0 / 33868800.0, -5309.0 / 25401600.0, 1.0 / 362880.0},
     {-1.0 / 18432.0, 1.0 / 2304.0, -1.0 / 1920.0, 1.0 / 10080.0}},  // n = 8
};
static constexpr K2Row K2_EXTENDED[7] = {
    {{-13.0 / 12.0, 1.0 / 6.0, 0.0 / 1.0, 0.0 / 1.0, 0.0 / 1.0},
     {1.0 / 1.0, 0.0 / 1.0, 0.0 / 1.0, 0.0 / 1.0}},  // n = 2
    {{-37.0 / 48.0, 1.0 / 24.0, 0.0 / 1.0, 0.0 / 1.0, 0.0 / 1.0},
     {-5.0 / 16.0, 1.0 / 2.0, 0.0 / 1.0, 0.0 / 1.0}},  // n = 3
    {{29.0 / 180.0, -223.0 / 720.0, 1.0 / 120.0, 0.0 / 1.0, 0.0 / 1.0},
     {-5.0 / 16.0, 1.0 / 6.0, 0.0 / 1.0, 0.0 / 1.0}},  // n = 4
    {{389.0 / 2880.0, -7.0 / 80.0, 1.0 / 720.0, 0.0 / 1.0, 0.0 / 1.0},
     {5.0 / 192.0, -5.0 / 32.0, 1.0 / 24.0, 0.0 / 1.0}},  // n = 5
    {{-53.0 / 6300.0, 1973.0 / 33600.0, -241.0 / 12600.0, 1.0 / 5040.0, 0.0 / 1.0},
     {5.0 / 192.0, -5.0 / 96.0, 1.0 / 120.0, 0.0 / 1.0}},  // n = 6
    {{-24161.0 / 3225600.0, 28099.0 / 1612800.0, -153.0 / 44800.0, 1.0 / 40320.0, 0.0 / 1.0},
     {-17.0 / 18432.0, 5.0 / 384.0, -5.0 / 384.0, 1.0 / 720.0}},  // n = 7
    {{17.0 / 79380.0, -689119.0 / 203212800.0, 133487.0 / 33868800.0, -13103.0 / 25401600.0, 1.0 / 362880.0},
     {-17.0 / 18432.0, 5.0 / 1152.0, -1.0 / 384.0, 1.0 / 5040.0}},  // n = 8
};
static constexpr double FACT[4] = {1.0, 1.0, 2.0, 6.0};

// `_phi`
static inline double phi(int n, double x, double root, double lg, double a, const K2Row *table) {
    const double x2 = x * x;
    const K2Row &t = table[n - 2];
    double pa = t.A[4], pb = t.B[3];
    for (int i = 3; i >= 0; i--) pa = pa * x2 + t.A[i];
    for (int i = 2; i >= 0; i--) pb = pb * x2 + t.B[i];
    if (n % 2) pa = pa * x;
    else pb = pb * x;
    double scale = a;
    for (int i = 0; i < n; i++) scale = scale * a;
    return scale * (pa * root + pb * lg);
}

// `k2_exact_moments`
static inline void exact_moments(double hi, double hj, double c, double a, int nd, bool ek, double *out) {
    const K2Row *table = ek ? K2_EXTENDED : K2_REDUCED;
    const int nphi = 2 * nd + 1;
    double corner[2][2][N_PHI] = {};
    for (int e = 0; e < 2; e++) {
        const double b = e ? c + hj : c;
        for (int g = 0; g < 2; g++) {
            const double t = g ? b - hi : b;
            const double x = t / a;
            const double root = std::sqrt(1.0 + x * x);
            double lg = std::asinh(std::fabs(x));
            if (x < 0.0) lg = -lg;
            for (int n = 2; n < nphi; n++) corner[e][g][n] = phi(n, x, root, lg, a, table);
        }
    }
    double powi[MAX_ND] = {1.0}, powj[MAX_ND] = {1.0};
    for (int i = 1; i < nd; i++) {
        powi[i] = powi[i - 1] * hi;
        powj[i] = powj[i - 1] * hj;
    }
    const auto outer = [&](int p, int m, int e) {
        double r = FACT[p] * corner[e][0][m + p + 1];
        for (int k = 0; k <= p; k++) r = r - FACT[p] / FACT[p - k] * powi[p - k] * corner[e][1][m + k + 1];
        return r;
    };
    for (int p = 0; p < nd; p++)
        for (int q = 0; q < nd; q++) {
            double s = 0.0;
            for (int k = 0; k <= q; k++) {
                const double term = FACT[q] / FACT[q - k] * powj[q - k] * outer(p, k + 1, 1);
                s = k % 2 ? s - term : s + term;
            }
            const double last = FACT[q] * outer(p, q + 1, 0);
            out[p * nd + q] = q % 2 ? s + last : s - last;
        }
}

// `k2_grid_moments`
static inline void grid_moments(double hi, double hj, double c, double a, int nd, bool ek, const double *t01,
                                const double *w01, size_t nq, double *out) {
    const double a2 = a * a;
    std::fill(out, out + nd * nd, 0.0);
    for (size_t x = 0; x < nq; x++) {
        const double u = t01[x] * hi, wu = w01[x] * hi;
        for (size_t y = 0; y < nq; y++) {
            const double v = t01[y] * hj, wv = w01[y] * hj;
            const double d = (v - u) + c;
            const double r2 = d * d + a2;
            const double r = std::sqrt(r2);
            double f = r;
            if (ek) f = f + a2 / (2.0 * r) - a2 * a2 / (4.0 * r2 * r);
            double up = wu * f;
            for (int p = 0; p < nd; p++) {
                double vq = wv;
                for (int q = 0; q < nd; q++) {
                    out[p * nd + q] += up * vq;
                    vq = vq * v;
                }
                up = up * u;
            }
        }
    }
}

// `k2_pair_moments`: false where the pair is outside the served range.
static inline bool pair_moments(double hi, double hj, double c, double a, int nd, bool ek, const double *t01,
                                const double *w01, size_t nq, double *out) {
    const double lo = std::min(hi, hj), top = std::max(hi, hj);
    if (a > MAX_A_OVER_H * top || lo < MIN_H_RATIO * top) return false;
    const double scale = -1.0 / (8.0 * 3.141592653589793);
    double grid[MAX_ND * MAX_ND];
    exact_moments(hi, hj, c, a, nd, ek, out);
    grid_moments(hi, hj, c, a, nd, ek, t01, w01, nq, grid);
    for (int i = 0; i < nd * nd; i++) out[i] = scale * (out[i] - grid[i]);
    return true;
}

// `_bspline_kernels._static_is_toeplitz`, np.allclose's rule: whether the
// edge's segments are one length, so a pair reads the same value anywhere.
static inline bool is_uniform(const double *arc, size_t n_ends) {
    const double h0 = arc[1] - arc[0];
    for (size_t i = 1; i + 1 < n_ends; i++)
        if (!(std::fabs((arc[i + 1] - arc[i]) - h0) <= 1e-15 + 1e-12 * std::fabs(h0))) return false;
    return true;
}

// `add_k2`. J is (n_k, nd, nd, nr, nc). Returns the pairs moved.
static inline int64_t add(std::complex<double> *J, const std::complex<double> *ks, size_t n_k, int nd,
                          const double *arc, size_t n_ends, const int64_t *rows, size_t nr, const int64_t *cols, size_t nc, double a,
                          bool ek, const double *t01, const double *w01, size_t nq) {
    if (nr == 0 || nc == 0 || n_ends < 2 || !(a > 0.0) || nd > MAX_ND) return 0;
    const bool uniform = is_uniform(arc, n_ends);
    // where each source segment sits in the window: by difference when the
    // columns are consecutive, which is every caller but a scattered group's
    bool run = true;
    for (size_t y = 1; y < nc && run; y++) run = cols[y] == cols[0] + static_cast<int64_t>(y);
    std::unordered_map<int64_t, size_t> at;
    if (!run)
        for (size_t y = 0; y < nc; y++) at[cols[y]] = y;
    const auto column = [&](int64_t j) -> int64_t {
        if (run) return j >= cols[0] && j < cols[0] + static_cast<int64_t>(nc) ? j - cols[0] : -1;
        const auto f = at.find(j);
        return f == at.end() ? -1 : static_cast<int64_t>(f->second);
    };
    double self[MAX_ND * MAX_ND], next[MAX_ND * MAX_ND];
    bool self_on = false, next_on = false;
    if (uniform) {
        const double h = arc[1] - arc[0];
        self_on = pair_moments(h, h, 0.0, a, nd, ek, t01, w01, nq, self);
        next_on = pair_moments(h, h, h, a, nd, ek, t01, w01, nq, next);
        if (!self_on && !next_on) return 0;
    }
    int64_t moved = 0;
    const size_t block = nr * nc;
    for (size_t x = 0; x < nr; x++) {
        const int64_t i = rows[x];
        for (int64_t j = i - 1; j <= i + 1; j++) {
            const int64_t y = column(j);
            if (y < 0) continue;
            const int64_t lo = std::min(i, j), up = std::max(i, j);
            double T[MAX_ND * MAX_ND];
            bool on = lo == up ? self_on : next_on;
            const double *M = lo == up ? self : next;
            if (!uniform) {
                const double hi = arc[lo + 1] - arc[lo], hj = arc[up + 1] - arc[up];
                on = pair_moments(hi, hj, up > lo ? hi : 0.0, a, nd, ek, t01, w01, nq, T);
                M = T;
            }
            if (!on) continue;
            for (size_t m = 0; m < n_k; m++) {
                const double kr = ks[m].real(), ki = ks[m].imag();
                const double k2r = kr * kr - ki * ki, k2i = kr * ki + ki * kr;
                for (int p = 0; p < nd; p++)
                    for (int q = 0; q < nd; q++) {
                        const double t = j < i ? M[q * nd + p] : M[p * nd + q];
                        double *z = reinterpret_cast<double *>(
                            J + (m * static_cast<size_t>(nd * nd) + static_cast<size_t>(p * nd + q)) * block + x * nc +
                            static_cast<size_t>(y));
                        z[0] += k2r * t;
                        if (k2i != 0.0) z[1] += k2i * t;
                    }
            }
            moved++;
        }
    }
    return moved;
}

}  // namespace same_edge_k2
