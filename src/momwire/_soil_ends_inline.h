// `_medium_spec.soil_free_ends` (momwire#2222) for the C++ front halves: a
// buried wire's FREE end in the ground plane is read as ending in the soil,
// moved to `gz - SOIL_END_DEPTH_TOLS * tol` with `tol` the wire's own touch
// tolerance. The Python docstring has the reasoning and the numbers; this is
// the same decision on the same operands, so the moved coordinate is the same
// bits (each front passes its own `ground_touch_tol` replica's values).
//
// `count(w)` is wire w's point count and `at(w, i)` a pointer to its point i's
// x, y, z. Every decision reads the points as given, and only then are the
// chosen ends moved, as the Python does.
#pragma once

#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace mw::soil {

constexpr double kDepthTols = 10.0;   // _medium_spec.SOIL_END_DEPTH_TOLS
constexpr double kClearTols = 100.0;  // _medium_spec.SOIL_END_CLEAR_TOLS

// (wire, at_start) per moved end, in the Python's order.
template <class Count, class At>
std::vector<std::pair<int64_t, bool>> free_ends(int64_t n_w, Count count, At at,
                                                const std::vector<double> &tol, double gz) {
    struct Candidate {
        int64_t w;
        bool start;
    };
    std::vector<Candidate> candidates;
    for (int64_t w = 0; w < n_w; w++) {
        const int64_t m = count(w);
        if (m < 2) continue;
        const double t = tol[static_cast<size_t>(w)];
        double zmin = at(w, 0)[2];
        for (int64_t i = 1; i < m; i++) zmin = std::min(zmin, at(w, i)[2]);
        if (!(zmin < gz - t)) continue;
        if (m > 2) {
            double imax = at(w, 1)[2];
            for (int64_t i = 2; i + 1 < m; i++) imax = std::max(imax, at(w, i)[2]);
            if (!(imax < gz - t)) continue;
        }
        const double zs = at(w, 0)[2], ze = at(w, m - 1)[2];
        if (zs > gz + t || ze > gz + t) continue;
        if (std::fabs(zs - gz) <= t) candidates.push_back({w, true});
        if (std::fabs(ze - gz) <= t) candidates.push_back({w, false});
    }
    std::vector<std::pair<int64_t, bool>> moved;
    if (candidates.empty()) return moved;
    for (const Candidate &c : candidates) {
        const double *p = at(c.w, c.start ? 0 : count(c.w) - 1);
        const double clear = kClearTols * tol[static_cast<size_t>(c.w)];
        bool near = false;
        for (int64_t v = 0; v < n_w && !near; v++) {
            if (v == c.w) continue;
            for (int64_t i = 0; i < count(v); i++) {
                const double *q = at(v, i);
                const double dx = q[0] - p[0], dy = q[1] - p[1], dz = q[2] - p[2];
                if (std::sqrt((dx * dx + dy * dy) + dz * dz) <= clear) {
                    near = true;
                    break;
                }
            }
        }
        if (!near) moved.push_back({c.w, c.start});
    }
    return moved;
}

// Apply `free_ends`' answer: the moved end's z, as the Python writes it.
template <class Count, class At>
std::vector<std::pair<int64_t, bool>> move_free_ends(int64_t n_w, Count count, At at,
                                                     const std::vector<double> &tol, double gz) {
    const auto moved = free_ends(n_w, count, at, tol, gz);
    for (const auto &e : moved)
        at(e.first, e.second ? 0 : count(e.first) - 1)[2] =
            gz - kDepthTols * tol[static_cast<size_t>(e.first)];
    return moved;
}

}  // namespace mw::soil
