#define HCA2_NO_EXACT 1
#include <chrono>
#include <random>
#include <algorithm>
#include "_hca2_atlas_inline.h"
#include "_hca_study_inline.h"
// batched rt entry, leaf-coherent and random order; agreement vs probe-0 reader
int main(int argc, char **argv) {
    const int fam = std::atoi(argv[2]);
    const int N = std::atoi(argv[3]);
    setenv(fam == 0 ? "MW_HCA2_ABOVE" : "MW_HCA2_BELOW", argv[1], 1);
    setenv(fam == 0 ? "MW_HCA_ABOVE" : "MW_HCA_BELOW", argv[1], 1);
    hca2::Table &T = fam == 0 ? hca2::above() : hca2::below();
    hca_study::Table &O = fam == 0 ? hca_study::above() : hca_study::below();
    std::mt19937_64 g(1209);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double rmx = 20.0, smx = fam == 0 ? 23.0 : 0.3;
    std::vector<double> rho(N), hh(N), r1(N), th(N);
    for (int i = 0; i < N; i++) {
        rho[i] = std::exp(std::log(1e-3) + u(g) * (std::log(rmx) - std::log(1e-3)));
        hh[i] = std::exp(std::log(5e-4) + u(g) * (std::log(smx) - std::log(5e-4)));
    }
    if (getenv("SORTED")) {
        std::vector<std::pair<double,int>> k(N);
        for (int i=0;i<N;i++){double a,b,r; auto *L=hca2::locate(T,rho[i],hh[i],a,b,r); k[i]={(double)(L-&T.leaves[0]) + 1e-3*b, i};}
        std::sort(k.begin(),k.end());
        std::vector<double> r2(N),h2(N); for(int i=0;i<N;i++){r2[i]=rho[k[i].second];h2[i]=hh[k[i].second];} rho=r2; hh=h2;
    }
    for (int i = 0; i < N; i++) { r1[i] = std::sqrt(rho[i]*rho[i]+hh[i]*hh[i]); th[i] = std::atan2(hh[i], rho[i]); }
    std::vector<double> sre(4 * 64), sim(4 * 64);
    double worst = 0, sink = 0;
    for (int i0 = 0; i0 < N; i0 += 64) {
        const int nb = std::min(64, N - i0);
        hca2::eval_soa_rt(T, nb, &rho[i0], &hh[i0], &r1[i0], &th[i0], sre.data(), sim.data(), 64);
        for (int b = 0; b < nb; b++) {
            hca2::cd s0[4];
            if (!hca_study::eval(O, rho[i0+b], hh[i0+b], s0)) continue;
            double m = 0, d = 0;
            for (int q = 0; q < 4; q++) { m = std::max(m, std::abs(s0[q])); d = std::max(d, std::abs(hca2::cd(sre[q*64+b], sim[q*64+b]) - s0[q])); }
            worst = std::max(worst, d / m);
        }
    }
    double best = 1e30;
    for (int rep = 0; rep < 5; rep++) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i0 = 0; i0 < N; i0 += 64) {
            const int nb = std::min(64, N - i0);
            hca2::eval_soa_rt(T, nb, &rho[i0], &hh[i0], &r1[i0], &th[i0], sre.data(), sim.data(), 64);
            sink += sre[0];
        }
        best = std::min(best, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / N);
    }
    std::printf("fam %d path %d sorted %d: max |d|/max|s| vs probe-0 reader %.2e; batched rt %.1f ns/read (%g)\n", fam, T.path, getenv("SORTED") != nullptr, worst, best, sink);
}
