// momwire#1517 step 1: the B-spline solver's FRONT half in C++, Python-free:
// what `BSplineSolver.__init__` and `compute_port_solution` do before the
// fill -- the duplicate-wire drop, the port checks, `_build_geometry`,
// `_build_basis_polynomials` (KCL rows and wire knots) and the port columns,
// bit for bit numpy's. `scripts/core_split/bspline_front_compare.py` holds
// every array to Python's.
#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mw {
namespace bspline {

// One wire's part of `_build_geometry`'s `per_wire`.
struct WireGeometry {
    std::vector<double> seg_l, seg_r, tangents;  // (n_total, 3) row-major
    std::vector<double> h_per_seg;               // (n_total,)
    std::vector<int64_t> edge_offsets;           // n_edges + 1
    std::vector<std::vector<double>> edge_arc_edges;  // per edge, n_e + 1
    std::vector<double> arc_at_knot;             // n_total + 1
    int64_t n_total = 0;
    // `inserted_knots` (`feed_break`, momwire#2407): the knots of this wire
    // that halving a fed segment added to the solved mesh, as indices into
    // `arc_at_knot`; a readout at the mesh knots drops them. Empty otherwise.
    std::vector<int64_t> inserted_knots;
};

struct Geometry {
    std::vector<WireGeometry> per_wire;
    std::vector<int64_t> seg_offsets;  // n_wires + 1
    int64_t n_segs_total = 0;
    std::vector<double> h_per_seg, tangents, seg_l, seg_r;  // global, concatenated
    // The crossing axes' per-segment factor on their plain Gauss order
    // (`CrossingContext.near_factor`, momwire#2354 follow-up); empty: none.
    std::vector<int64_t> near_factor;
};

// The constructor's wire-indexed arguments, before and after
// `_wire_spec.drop_duplicated_wires` (momwire#1042 / #1333).
struct WireArgs {
    std::vector<std::vector<double>> polylines;      // (n_points, 3) each
    std::vector<std::vector<int64_t>> n_per_edge;    // per wire, per edge
    // `wire_radius`: one value, or one per wire (`radius_per_wire`)
    std::vector<double> radius;
    bool radius_per_wire = false;
    // `wire_conductivity` (NaN: none) and `distributed_rlc` (kind 0: None),
    // per wire when given
    bool has_conductivity = false;
    std::vector<double> conductivity;
    struct RLC {
        int kind = 0;
        double r = 0, l = 0, c = 0, skin = 0;
    };
    bool has_rlc = false;
    std::vector<RLC> rlc;
    // the sites' wire indices (`feeds` then `node_gaps`), with their payloads
    struct Feed {
        int64_t wire = 0;
        double arc = 0;
        // `feed_loads` (momwire#2407): equal for equal loads, -1 with none;
        // whether the load is all the feed is for
        int64_t load = -1;
        bool load_only = false;
    };
    std::vector<Feed> feeds;
    struct Gap {
        int64_t wire = 0;
        bool at_start = true;
    };
    std::vector<Gap> node_gaps;
    // declared `junctions`: (wire, at_start) members; none -> inferred
    bool junctions_given = false;
    std::vector<std::vector<std::pair<int64_t, bool>>> junctions;
    // `wire_labels` (momwire#2111): per wire, the deck's own GW tags, which a
    // refusal that names a wire names (`_wire_spec.wire_name`); empty: none
    std::vector<std::vector<int64_t>> labels;
};

// `WireDedup`: the caller's wire count, the kept wires (caller's indices)
// and each dropped copy (copy, kept twin, reversed), sorted by copy.
struct WireDedup {
    bool active = false;
    int64_t n_input = 0;
    std::vector<int64_t> kept;
    struct Dropped {
        int64_t copy = 0, twin = 0;
        bool reversed = false;
    };
    std::vector<Dropped> removed;
};

// Python's ValueError (its message) and NotImplementedError, from the front.
struct FrontValueError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// `_surface_height.StandOffFloorError`, a ValueError subclass: what a deck
// seam prints as a refusal (BSplineSeamEngine::build), the rest as ValueError.
struct FrontStandOffFloor : FrontValueError {
    using FrontValueError::FrontValueError;
};
// a ValueError carrying `_wire_spec.DuplicateWireRefusal`: a wire listed
// twice the constructor cannot merge. `copy` / `twin` are the solver's wire
// indices and `why` the reason, for a deck seam that names the deck's own
// tags (momwire#2107).
struct FrontDuplicateWire : FrontValueError {
    FrontDuplicateWire(const std::string &m, std::size_t c, std::size_t t, const std::string &w)
        : FrontValueError(m), copy(c), twin(t), why(w) {}
    std::size_t copy, twin;
    std::string why;
};
struct FrontNotPorted : std::runtime_error {
    using std::runtime_error::runtime_error;
    // `python`: the message is Python's own NotImplementedError sentence (the
    // crossing serve's scope, `_below_interface.crossing_junctions`), which a
    // caller may print as the solver's refusal; else this copy's label
    FrontNotPorted(const std::string &m, bool py) : std::runtime_error(m), python(py) {}
    bool python = false;
};

// `drop_duplicated_wires("BSplineSolver", ...)` with no junction-indexed
// ports: `args` reduced in place, the dedup returned. Refuses as Python does
// (FrontValueError); inferred junctions throw FrontNotPorted.
WireDedup drop_duplicated_wires(WireArgs &args);

// `_medium_spec.soil_free_ends` (momwire#2222), as `BSplineSolver.__init__`
// applies it right after the dedup: a buried wire's free end in the plane at
// `gz` is moved into the soil. Called only with a ground.
void soil_free_ends(WireArgs &args, double gz);

// `polylines[w]`: (n_points, 3) row-major; `n_per_edge[w]`: one count per
// edge. Throws std::invalid_argument("wire W edge E has zero length") where
// Python raises that ValueError.
//
// `refine` (`feed_break`, momwire#2407; `_feed_refine_sites`): per wire, the
// caller's segments (indices along the wire, ascending) each solved as two
// halves (`_halved_wire_geometry`). Null or empty: the flag-off geometry.
using WireSites = std::map<int64_t, std::vector<int64_t>>;
Geometry build_geometry(const std::vector<std::vector<double>> &polylines,
                        const std::vector<std::vector<int64_t>> &n_per_edge,
                        const WireSites *refine = nullptr);

// `feed_break` (momwire#2407), on a point feed with no smoothing at degree
// 2: `_feed_refine_sites`, per wire the caller's segments whose centre
// carries a kept point port (read off `args`' wires, counts and feeds
// alone). Every feed is a port: a source, a lumped load, a TL / NT end.
// `ports[i]` is `_feed_break_ports`: feed i is broken, whatever its
// neighbours are. A port that is only a load with an equal load within one
// segment of it on its wire (a SPREAD LOAD: an LD over a range,
// `_feed_spread_loads`) is not, silently; nor is a port on neither a knot nor
// a segment centre, or on a wire's end, or one whose solved segments beside
// the break are under FEED_BREAK_MIN_H_OVER_A radii: `declined` (Python
// solves it as off, with a FeedBreakDeclined warning when the feature was
// asked for). `on_knot` is set when a kept port sits on an interior knot
// (broken there with no halving).
// The guard holds only where the exact kernel does not run on the deck as
// broken (`_feed_break_kernel_runs`), which the caller decides: with
// `keep_short` a port under the guard is kept and `short_kept` set, so the
// caller can ask "auto" on that front and, when it stays off, call again
// without `keep_short` (`BSplineSeamEngine::build`).
// `bspline.FEED_BREAK_MIN_H_OVER_A` (momwire#2407's guard).
constexpr double FEED_BREAK_MIN_H_OVER_A = 4.0;
// `siblings` (`_feed_break_siblings`, `_congruent_elements.sibling_sites`):
// the breaks placed, with no source, on each congruent sibling of a broken
// element (a translate of it: `wire_to_element`'s elements, grouped by the
// geometric part of ArrayBlock's shape signature on the caller's mesh), at
// the corresponding segment centre (halved, so in `sites` too) or knot; per
// break its wire and arclength, sorted by (wire, half position).
struct FeedRefine {
    WireSites sites;
    std::vector<bool> ports;
    bool on_knot = false;
    bool declined = false;
    bool short_kept = false;
    std::vector<std::pair<int64_t, double>> siblings;
};
FeedRefine feed_refine_sites(const WireArgs &args, bool keep_short = false);

// `_feed_break_sites(geom)`: per wire, the interior knots of the SOLVED mesh
// a kept port (`refine.ports`) or a sibling break (`refine.siblings`) sits
// on (each halved centre among them), ascending.
WireSites feed_break_sites(const WireArgs &args, const Geometry &g, const FeedRefine &refine);

// `_build_basis_polynomials` (with `_wire_endpoint_status` and
// `_kcl_row_junctions`): per kept basis its (d+1) wing segments and their
// polynomial coefficients, the KCL rows, and each wire's knots.
struct Basis {
    int degree = 2;
    int64_t n_basis = 0;
    std::vector<int64_t> supp_seg;  // (n_basis, d+1), 0 past a truncated wing
    std::vector<double> polys;      // (n_basis, d+1, d+1)
    int64_t n_kcl = 0;
    std::vector<double> kcl_A;      // (n_kcl, n_basis)
    std::vector<std::vector<double>> wire_knots;
    // `_wire_endpoint_status`: per wire, "free" (-1), "ground" (-2) or the
    // junction index, at the start and at the end
    std::vector<int64_t> start_status, end_status;
    // per wire, the global index of its directional basis at the start /
    // the end (-1: none), which a node gap's column names
    std::vector<int64_t> start_dir, end_dir;
    std::vector<bool> grounded_junction;
    // per wire, (basis j of its knot vector, global basis index) per kept
    // basis: `wire_basis_global`'s mapping
    std::vector<std::vector<std::pair<int64_t, int64_t>>> wire_globals;
    // `_wire_media`: per wire 1 when BELOW the interface (a buried wire);
    // `_crossing_junctions`' census before its scope checks
    std::vector<uint8_t> below_wire;
    std::vector<int64_t> crossing;
    // `_node_gap_crossing_junctions` (momwire#1282, #1569): the crossing
    // junctions a node gap names, grounded by geometry but given a KCL row
    // and served a gap (per junction, true when so)
    std::vector<bool> gap_crossing;
    // `feed_break` (momwire#2407): per wire, its knots of multiplicity d
    // (indices into `arc_at_knot`), and `seg_first[s]`, the first of the d+1
    // bases nonzero on segment s (`_feed_break_seg_first`). Both empty for a
    // wire with no break, whose segment s sees bases s..s+d.
    std::vector<std::vector<int64_t>> breaks;
    std::vector<std::vector<int64_t>> seg_first;
};

// `ground_z` given or not; `radii` per wire (the conductor's, for the
// stand-off floor); `lower_medium` the Sommerfeld ground's half-space. The
// wires are labelled by medium (`below_wire`, `crossing`); a geometry Python
// refuses by medium, and a wire below the stand-off floor, throw
// FrontNotPorted; an edge lying in the plane throws FrontValueError with
// Python's sentence.
Basis build_basis(const Geometry &g, const std::vector<std::vector<double>> &polylines,
                  const std::vector<std::vector<std::pair<int64_t, bool>>> &junctions,
                  const std::vector<double> &radii, bool has_ground, double ground_z,
                  int degree = 2, bool lower_medium = false,
                  const std::vector<std::pair<int64_t, bool>> &gap_members = {},
                  const std::vector<std::vector<int64_t>> *labels = nullptr,
                  const WireSites *breaks = nullptr);

// The constructor's port spec after the duplicate drop, in its order:
// `feeds` (at least one entry unless node gaps drive), then
// `normalize_junctions` (`check_junction_coincidence`) and
// `normalize_node_gaps`. Throws FrontValueError with Python's sentence;
// a non-coincident junction throws FrontNotPorted.
void check_ports(const WireArgs &args);

// `_node_gap_columns`: (n_basis, n_gaps) row-major, the sigma-signed unit
// indicator of each named member's directional basis.
std::vector<double> node_gap_columns(const WireArgs &args, const Basis &b);

// `_port_columns`' B for the seam's ports, (n_basis, n_feeds + n_gaps)
// row-major, real (numpy's complex128 holds +0 imaginary parts): each gap
// feed's delta-gap source vector (`_build_source_vector`, the point model,
// v_m = Phi_m(s_f) with the wire-end clip), then the node-gap columns. The
// constraint rows are `b.kcl_A` (no junction ports). A feed off its wire's
// knot range throws FrontNotPorted (Python raises there).
std::vector<double> port_columns(const WireArgs &args, const Geometry &g, const Basis &b);

}  // namespace bspline
}  // namespace mw
