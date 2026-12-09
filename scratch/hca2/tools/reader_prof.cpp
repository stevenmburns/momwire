#define HCA2_NO_EXACT 1
#include <chrono>
#include <random>
#include <map>
#include "_hca2_atlas_inline.h"
int main(int argc, char **argv) {
    const int fam = std::atoi(argv[2]);
    const int N = std::atoi(argv[3]);
    setenv(fam == 0 ? "MW_HCA2_ABOVE" : "MW_HCA2_BELOW", argv[1], 1);
    hca2::Table &T = fam == 0 ? hca2::above() : hca2::below();
    std::map<std::pair<int,int>,int> deg;
    for (auto &L : T.leaves) deg[{L.pa, L.pb}]++;
    for (auto &kv : deg) std::printf("(%d,%d)x%d ", kv.first.first, kv.first.second, kv.second);
    std::printf("\n");
    std::mt19937_64 g(1209);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double rmx = 20.0, smx = fam == 0 ? 23.0 : 0.3;
    std::vector<double> rho(N), hh(N);
    for (int i = 0; i < N; i++) {
        rho[i] = std::exp(std::log(1e-3) + u(g) * (std::log(rmx) - std::log(1e-3)));
        hh[i] = std::exp(std::log(5e-4) + u(g) * (std::log(smx) - std::log(5e-4)));
    }
    double terms = 0, sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; i++) { double a, b, r1; auto *L = hca2::locate(T, rho[i], hh[i], a, b, r1); terms += (L->pa+1)*(L->pb+1); sink += a; }
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; i++) { double a, b, r1; auto *L = hca2::locate(T, rho[i], hh[i], a, b, r1);
        double Ta[41], Tb[41]; hca2::cheb((a - L->ca) * L->sa, L->pa, Ta); hca2::cheb((b - L->cb) * L->sb, L->pb, Tb); sink += Ta[L->pa] + Tb[L->pb]; }
    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; i++) { hca2::cd s[4]; hca2::eval1(T, rho[i], hh[i], s); sink += s[0].real(); }
    auto t3 = std::chrono::steady_clock::now();
    auto ns = [&](auto x, auto y) { return std::chrono::duration<double, std::nano>(y - x).count() / N; };
    std::printf("mean terms %.1f; locate %.1f ns, +cheb %.1f ns, full %.1f ns (%g)\n", terms / N, ns(t0,t1), ns(t1,t2), ns(t2,t3), sink);
}
