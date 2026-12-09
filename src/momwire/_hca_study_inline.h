// STUDY ONLY (PROBE A, hca-1208): the half-space kernel atlas's 2D classes
// read in place of the shipped (R1, theta) grids. Never upstream.
//
// MW_HCA_ABOVE=<file> / MW_HCA_BELOW=<file>: a table written by
// scratch/hca-1208/stage1.py (tensor Chebyshev leaves over (R1, theta) polar
// boxes, or (log rho, h) slabs past R1 = 1.2 m below). A query outside the
// table's leaves falls back to the shipped grid read and is counted.
// MW_HCA_NOISE=eps multiplies every table value by (1 + eps u), u uniform in
// [-1, 1] from a hash of the query (deterministic, thread-safe).
// Counters print at exit to stderr when either table is on.
#pragma once

#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "_somm_kernel_core.h"

namespace hca_study {

using cd = std::complex<double>;

struct Leaf {
    int kind = 0;  // 0 polar (a = R1, b = theta), 1 slab (a = log rho, b = h)
    double a0 = 0, a1 = 0, b0 = 0, b1 = 0;
    int pa = 0, pb = 0;
    std::vector<cd> c;  // (pa+1, pb+1, 4)
};

struct Counters {
    std::atomic<unsigned long long> hit{0}, miss{0}, miss_small{0};
};

struct Table {
    bool on = false;
    int fam = 0, split = 0;
    double noise = 0.0;
    std::vector<Leaf> leaves;
    double rmin = 1e300, rmax = 0;
    Counters *cnt = nullptr;
};

inline void report();

inline Table load(const char *env, int want_fam) {
    Table t;
    const char *p = std::getenv(env);
    if (!p || !*p) return t;
    FILE *f = std::fopen(p, "rb");
    if (!f) {
        std::fprintf(stderr, "HCA: cannot open %s\n", p);
        std::abort();
    }
    char mg[4];
    int32_t hdr[3];
    if (std::fread(mg, 1, 4, f) != 4 || std::memcmp(mg, "HCA1", 4) != 0 ||
        std::fread(hdr, 4, 3, f) != 3) {
        std::fprintf(stderr, "HCA: bad table %s\n", p);
        std::abort();
    }
    t.fam = hdr[0];
    t.split = hdr[1];
    if (t.fam != want_fam) {
        std::fprintf(stderr, "HCA: %s is family %d, wanted %d\n", p, t.fam, want_fam);
        std::abort();
    }
    for (int i = 0; i < hdr[2]; i++) {
        Leaf L;
        int32_t kind, pa, pb;
        double box[4];
        if (std::fread(&kind, 4, 1, f) != 1 || std::fread(box, 8, 4, f) != 4 ||
            std::fread(&pa, 4, 1, f) != 1 || std::fread(&pb, 4, 1, f) != 1) {
            std::fprintf(stderr, "HCA: truncated %s\n", p);
            std::abort();
        }
        L.kind = kind;
        L.a0 = box[0];
        L.a1 = box[1];
        L.b0 = box[2];
        L.b1 = box[3];
        L.pa = pa;
        L.pb = pb;
        L.c.resize(static_cast<size_t>((pa + 1) * (pb + 1) * 4));
        if (std::fread(L.c.data(), sizeof(cd), L.c.size(), f) != L.c.size()) {
            std::fprintf(stderr, "HCA: truncated %s\n", p);
            std::abort();
        }
        if (L.kind == 0) {
            t.rmin = std::min(t.rmin, L.a0);
            t.rmax = std::max(t.rmax, L.a1);
        }
        t.leaves.push_back(std::move(L));
    }
    std::fclose(f);
    const char *nz = std::getenv("MW_HCA_NOISE");
    t.noise = nz ? std::atof(nz) : 0.0;
    t.cnt = new Counters();
    t.on = true;
    std::fprintf(stderr, "HCA: %s loaded, %zu leaves, noise %g\n", p, t.leaves.size(), t.noise);
    return t;
}

inline Table &above() {
    static Table t = [] {
        Table x = load("MW_HCA_ABOVE", 0);
        if (x.on) std::atexit(report);
        return x;
    }();
    return t;
}
inline Table &below() {
    static Table t = [] {
        Table x = load("MW_HCA_BELOW", 1);
        if (x.on && !above().on) std::atexit(report);
        return x;
    }();
    return t;
}

inline void cheb(double x, int p, double *T) {
    T[0] = 1.0;
    if (p >= 1) T[1] = x;
    for (int i = 2; i <= p; i++) T[i] = 2.0 * x * T[i - 1] - T[i - 2];
}

inline double hash_u(double a, double b) {  // deterministic uniform [-1, 1]
    uint64_t x, y;
    std::memcpy(&x, &a, 8);
    std::memcpy(&y, &b, 8);
    uint64_t h = x * 0x9E3779B97F4A7C15ull ^ (y + 0x632BE59BD9B4E019ull + (x << 6) + (x >> 2));
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 33;
    return (static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

// The four surfaces at (rho, hh). False when no leaf holds the point.
inline bool eval(const Table &t, double rho, double hh, cd surf[4]) {
    const double r1 = std::sqrt(rho * rho + hh * hh);
    double th = std::atan2(hh, rho);
    if (th < 0.0) th = 0.0;
    if (th > 0.5 * M_PI) th = 0.5 * M_PI;
    const bool use_slab = t.split && r1 > 1.2;
    const double la = rho > 0 ? std::log(rho) : -1e300;
    for (const Leaf &L : t.leaves) {
        double a, b;
        if (L.kind == 0) {
            if (use_slab) continue;
            a = r1;
            b = th;
        } else {
            if (!use_slab) continue;
            a = la;
            b = hh;
        }
        if (a < L.a0 || a > L.a1 || b < L.b0 || b > L.b1) continue;
        const double xa = (2.0 * a - (L.a0 + L.a1)) / (L.a1 - L.a0);
        const double xb = (2.0 * b - (L.b0 + L.b1)) / (L.b1 - L.b0);
        double Ta[64], Tb[64];
        cheb(xa, L.pa, Ta);
        cheb(xb, L.pb, Tb);
        cd acc[4] = {};
        const int nb = L.pb + 1;
        for (int i = 0; i <= L.pa; i++) {
            cd row[4] = {};
            const cd *ci = &L.c[static_cast<size_t>(i * nb * 4)];
            for (int j = 0; j < nb; j++)
                for (int k = 0; k < 4; k++) row[k] += ci[j * 4 + k] * Tb[j];
            for (int k = 0; k < 4; k++) acc[k] += row[k] * Ta[i];
        }
        double m = 1.0;
        if (t.noise != 0.0) m = 1.0 + t.noise * hash_u(rho, hh);
        for (int k = 0; k < 4; k++) surf[k] = acc[k] * m;
        t.cnt->hit.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    t.cnt->miss.fetch_add(1, std::memory_order_relaxed);
    if (r1 < t.rmin) t.cnt->miss_small.fetch_add(1, std::memory_order_relaxed);
    return false;
}

inline void report() {
    const Table &a = above();
    const Table &b = below();
    if (a.on)
        std::fprintf(stderr, "HCA above: hit %llu miss %llu (of which R1 < table min %llu)\n",
                     a.cnt->hit.load(), a.cnt->miss.load(), a.cnt->miss_small.load());
    if (b.on)
        std::fprintf(stderr, "HCA below: hit %llu miss %llu (of which R1 < table min %llu)\n",
                     b.cnt->hit.load(), b.cnt->miss.load(), b.cnt->miss_small.load());
}


// REF-1 (above only): MW_REF_EXACT=1 makes every above-ground remainder read
// the pointwise six-integral evaluator (NEC-2 eqs 156-159 assembled exactly as
// `iv_surfaces` does), no interpolation; MW_REF_RTOL (default 1e-12).
struct Ref {
    bool on = false;
    cd eps_t;
    double k2 = 0, omega = 0, mu = 0, rtol = 1e-12;
    std::atomic<unsigned long long> n{0};
};
inline Ref &ref() {
    static Ref r;
    return r;
}
inline void ref_report() {
    std::fprintf(stderr, "HCA REF-1 exact reads %llu\n", ref().n.load());
}
inline void ref_set(cd eps_t, double k2, double omega, double mu) {
    const char *e = std::getenv("MW_REF_EXACT");
    if (!e || !*e || *e == '0') return;
    Ref &r = ref();
    if (!r.on) std::atexit(ref_report);
    r.eps_t = eps_t;
    r.k2 = k2;
    r.omega = omega;
    r.mu = mu;
    const char *rt = std::getenv("MW_REF_RTOL");
    r.rtol = rt ? std::atof(rt) : 1e-12;
    r.on = true;
    std::fprintf(stderr, "HCA REF-1 params eps %.17g %.17g k2 %.17g omega %.17g mu %.17g\n", eps_t.real(), eps_t.imag(), k2, omega, mu);
}
inline void ref_eval(double rho, double hh, cd surf[4]) {
    Ref &R = ref();
    R.n.fetch_add(1, std::memory_order_relaxed);
    const double r1 = std::sqrt(rho * rho + hh * hh);
    const double k2 = R.k2, k2s = k2 * k2;
    const cd k1s = k2s * R.eps_t;
    const cd c1 = cd(0.0, -1.0) * R.omega * R.mu / (4.0 * M_PI * k2s);
    if (r1 == 0.0) {
        const cd c2 = (k1s - k2s) / (k1s + k2s);
        const cd c3 = k2s * (k1s - k2s) / ((k1s + k2s) * (k1s + k2s));
        const double q1 = 1.0, q2 = 0.5;  // theta = 0 side is not reached at R1 = 0 here
        (void)q1;
        surf[0] = cd(0.0, 0.0);
        surf[1] = c1 * c3 * k1s;
        surf[2] = c1 * k2s * (c2 - c3 + c3 * q2);
        surf[3] = -c1 * k2s * (c2 - c3 * q2);
        return;
    }
    cd six[6];
    somm_core::six_integrals(R.eps_t, k2, rho, hh, R.rtol, 0, six);
    const cd phase = r1 * std::exp(cd(0.0, k2 * r1));
    const cd cp = c1 * phase;
    surf[0] = cp * k1s * six[2];
    surf[1] = cp * k1s * (six[1] + k2s * six[4]);
    surf[2] = cp * k2s * (six[0] + six[5]);
    surf[3] = -cp * k2s * (six[3] + six[5]);
}

}  // namespace hca_study
