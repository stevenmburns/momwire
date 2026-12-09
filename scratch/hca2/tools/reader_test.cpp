// STUDY hca2-1209: the vectorised reader vs probe 0's scalar reader, point
// by point, and ns per read. usage: reader_test TABLE FAM N
#define HCA2_NO_EXACT 1
#include <chrono>
#include <random>
#include "_hca2_atlas_inline.h"
#include "_hca_study_inline.h"
int main(int argc, char **argv) {
    const char *file = argv[1];
    const int fam = std::atoi(argv[2]);
    const int N = std::atoi(argv[3]);
    setenv(fam == 0 ? "MW_HCA2_ABOVE" : "MW_HCA2_BELOW", file, 1);
    setenv(fam == 0 ? "MW_HCA_ABOVE" : "MW_HCA_BELOW", file, 1);
    hca2::Table &T = fam == 0 ? hca2::above() : hca2::below();
    hca_study::Table &O = fam == 0 ? hca_study::above() : hca_study::below();
    std::mt19937_64 g(1209);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double rmx = 20.0, smx = fam == 0 ? 23.0 : 0.3;
    std::vector<double> rho(N), hh(N);
    for (int i = 0; i < N; i++) {
        rho[i] = std::exp(std::log(1e-3) + u(g) * (std::log(rmx) - std::log(1e-3)));
        hh[i] = std::exp(std::log(5e-4) + u(g) * (std::log(smx) - std::log(5e-4)));
    }
    std::vector<double> sre(4 * N), sim(4 * N);
    // correctness: every read, new vs old
    double worst = 0;
    long nold_miss = 0, nnew_miss = 0, both = 0;
    for (int i = 0; i < N; i++) {
        hca2::cd s1[4], s0[4];
        double a, b, r1;
        const hca2::Leaf *L = hca2::locate(T, rho[i], hh[i], a, b, r1);
        const bool ok0 = hca_study::eval(O, rho[i], hh[i], s0);
        if (!L) nnew_miss++;
        if (!ok0) nold_miss++;
        if (!L || !ok0) continue;
        hca2::eval1(T, rho[i], hh[i], s1);
        double m = 0, d = 0;
        for (int q = 0; q < 4; q++) {
            m = std::max(m, std::abs(s0[q]));
            d = std::max(d, std::abs(s1[q] - s0[q]));
        }
        worst = std::max(worst, d / m);
        both++;
    }
    std::printf("fam %d path %d: %ld compared, misses new %ld old %ld, max |d|/max|s| %.3e\n", fam, T.path, both,
                nnew_miss, nold_miss, worst);
    // timing, single thread: batched new, then old
    std::vector<double> rr, hv;
    for (int i = 0; i < N; i++) {
        double a, b, r1;
        if (hca2::locate(T, rho[i], hh[i], a, b, r1)) {
            rr.push_back(rho[i]);
            hv.push_back(hh[i]);
        }
    }
    const int n = static_cast<int>(rr.size());
    double sink = 0;
    for (int rep = 0; rep < 3; rep++) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i0 = 0; i0 < n; i0 += 64) {
            const int nb = std::min(64, n - i0);
            hca2::eval_soa(T, nb, &rr[i0], &hv[i0], &sre[0], &sim[0], 64);
            sink += sre[0];
        }
        auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; i++) {
            hca2::cd s[4];
            hca_study::eval(O, rr[i], hv[i], s);
            sink += s[0].real();
        }
        auto t2 = std::chrono::steady_clock::now();
        std::printf("  rep %d: new %.1f ns/read, old %.1f ns/read (sink %g)\n", rep,
                    std::chrono::duration<double, std::nano>(t1 - t0).count() / n,
                    std::chrono::duration<double, std::nano>(t2 - t1).count() / n, sink);
    }
}
