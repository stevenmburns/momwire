// The crossing-node separation floor (momwire#2209, momwire#2314) for the C++
// front halves that check it: bs2's, sg's and razor2p's. One copy so the
// three cannot drift. The Python names are the reference
// (`_below_interface.MIN_CROSSING_NODE_SEPARATION_M`,
// `MIN_CROSSING_NODE_SEPARATION_RADII`, `crossing_node_floor`,
// `_binding_crossing_nodes` and `crossing_node_floor_refusal`); the
// printout gates hold the sentence equal byte for byte, and
// `tests/test_crossing_node_floor_2314.py` holds the constants equal.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

namespace mw {

// _below_interface.MIN_CROSSING_NODE_SEPARATION_M
inline constexpr double kMinCrossingNodeSeparationM = 0.02;
// _below_interface.MIN_CROSSING_NODE_SEPARATION_RADII
inline constexpr double kMinCrossingNodeSeparationRadii = 10.0;

// `crossing_node_floor(radius)`: Python's max(), which returns its first
// argument on a tie.
inline double crossing_node_floor(double radius) {
    const double by_radius = kMinCrossingNodeSeparationRadii * radius;
    return by_radius > kMinCrossingNodeSeparationM ? by_radius : kMinCrossingNodeSeparationM;
}

namespace crossing_floor_detail {
inline std::string g(double x) {  // Python's f"{x:.6g}" (and f"{x:g}")
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6g", x);
    return std::string(buf);
}
}  // namespace crossing_floor_detail

// `crossing_node_floor_refusal(j_a, j_b, p_a, p_b, sep, radius)`
inline std::string crossing_node_floor_refusal(int64_t j_a, int64_t j_b, const double *p_a, const double *p_b,
                                               double sep, double radius) {
    using crossing_floor_detail::g;
    const double lim = crossing_node_floor(radius);
    const bool radius_binds = lim > kMinCrossingNodeSeparationM;
    const std::string c_a = g(kMinCrossingNodeSeparationRadii);
    const std::string binding =
        radius_binds ? "the wire radius binds: a = " + g(radius) + " m, so the floor is " + c_a + "a = " + g(lim) +
                           " m, and separation / a = " + g(sep / radius) + " is under " + c_a
                     : "the " + g(kMinCrossingNodeSeparationM) + " m term binds (a = " + g(radius) +
                           " m, separation / a = " + g(sep / radius) + ")";
    return "crossing junctions " + std::to_string(j_a) + " and " + std::to_string(j_b) + ", at (" + g(p_a[0]) + ", " +
           g(p_a[1]) + ") and (" + g(p_b[0]) + ", " + g(p_b[1]) + "), stand " + g(sep) +
           " m apart: the crossing serve completes several crossing nodes per deck from max(" +
           g(kMinCrossingNodeSeparationM) + " m, " + c_a +
           " x the larger wire radius at either node) apart, the closest separation its two-node gates were "
           "measured to hold at (antennaknobs plan U9, momwire#2209, momwire#2314), and closer crossing nodes have "
           "no measured completion. Here " +
           binding + ". Move the two nodes at least " + g(lim) + " m apart" +
           (radius_binds ? ", or use thinner wires at them" : "") +
           ", or bring their wires to the interface as ONE crossing node: one above wire over the buried wires (the "
           "node fan, momwire#524)";
}

}  // namespace mw
