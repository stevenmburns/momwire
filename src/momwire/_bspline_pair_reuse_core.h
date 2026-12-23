// bs2's fill-pair reuse on the common core (momwire#2063 stage 3): the census
// that finds which (observer segment, source segment) pairs of the Galerkin
// moment fill share their moments, and the gather of a window of the moment
// tensor from one value per class. Python-free; `_accel_bspline_pair_reuse.cpp`
// binds it for the Python route.
//
// WHAT THE MOMENTS READ. The off-edge fill (`seg_seg_full_moments_bspline*`)
// gives, for observer segment i (end points l_i, r_i) and source segment j,
//
//     J[p, P, i, j] = int int u^p u'^P G(R) du du',   R^2 = |x - x'|^2 + a_i^2,
//
// x = l_i + t (r_i - l_i), x' = l_j + t' (r_j - l_j) on each segment's own
// Gauss rule, u, u' the arc lengths. Of the pair's geometry it reads exactly:
// the two lengths h_i, h_j (the moments' polynomial variables and measures),
// the observer's radius a_i, |x - x'|^2, and the quadrature tier (centre
// distance over the longer length, momwire#906) with its per-segment phase
// guard (k h, momwire#920). With m the centre difference and A = r_i - l_i,
// B = r_j - l_j,
//
//     |x - x'|^2 = m.m + 2 s m.A - 2 s' m.B + s^2 A.A + s'^2 B.B - 2 s s' A.B,
//
// s = t - 1/2, s' = t' - 1/2: so (h_i, h_j, m.m, m.A, m.B, A.B) are the
// pair's complete invariants under every rigid motion, reflections included
// (the Gram matrix of A, B, m), and two pairs agreeing on them have the same
// moments. Under the extended kernel the pair also reads whether it is
// eligible (group_i[i] == group_j[j] >= 0) and, when eligible, the source
// tube's radius b_j. Tangents enter only later, in the assembly, from the
// pair's own segments; the basis functions likewise (`supp`, `polys`), so a
// junction or an end basis needs nothing of the plan.
//
// A pair's moments do not depend on the other pairs of its call (the tier and
// phase guard are per pair, momwire#920; the lane path is gated to the bit
// against the pair-at-a-time walk, momwire#1290), so a class value evaluated
// in a group's call is the member's own value up to the key's rounding, and
// a near pair's own class is its fill's bits.
//
// THE KEY quantises m.m, m.A, m.B and A.B on one step, 2^-KEY_BITS of D^2,
// D = max(|m| - (h_i + h_j) / 2, a_i) floored to a power of two: the error a
// member's R^2 carries is then at most ~2^-KEY_BITS of R^2 wherever on the
// pair, whatever the ratio h / D. h_i, h_j enter on a step of their own
// (`LENGTH_BITS`), never of D (razor's finding, momwire#1971: the moments are
// proportional to the lengths, so a length on a step of D errs by D / h
// relative); a_i and b_j enter exactly, by type.
//
// RECIPROCITY (one code bit). Read from the source's side, the pair's moments
// are the transpose, J[P, p, j, i] = J[p, P, i, j], when a_i = a_j (and,
// eligible, b_i = b_j): the same integral with the regularisation radius
// unchanged. Such a pair keys on the smaller of its two forms, the second
// being the first with h_i, h_j swapped and m -> -m; the gather transposes a
// member whose form differs from its representative's. A copy either way.
//
// ORIENTATION is not folded: a reversed segment negates m.A or m.B, so it
// keys apart. Folding would take a (d+1) x (d+1) binomial on each side
// (u -> h - u), arithmetic on every copy; it is left for when its drift is
// measured (on the 10-element Yagi it would halve the classes again).
//
// SAME-EDGE PAIRS (momwire#2063 step 3) are not the off-edge kernel's: the
// fill without reuse computes them by the same-edge routine, the analytic
// static moments plus the regularised smooth part on the edge's 1-D arc
// (`_seg_seg_static_moments`, `_seg_seg_reg_moments`). So they are keyed
// APART (`Key::Apart`): each class is evaluated by that routine at its
// representative (`same_edge_class_values`, `_bspline_fill_core.h`), and the
// key carries a ROUTINE BIT (the top bit of w[0], which no general key sets),
// so a class never holds pairs of both routines and every pair takes the
// value of the routine its own fill uses. The key is what the routine reads:
// the edge's segment length h EXACTLY, by type (the static part is its
// Toeplitz table's entry j - i, the same doubles for every pair of one
// offset), the radius by type, and the integer offset |j - i| with one code
// bit for reciprocity ((s, o) is the transpose of (o, s): one edge, one
// radius, one EK group). The regularised part also reads the arcs, which
// differ from pair to pair of one offset by their own rounding (an arc is
// fl(i h), so up to i 2^-53 of h); its kernel (e^{-jkR} - 1) / R is smooth,
// so a member's value errs by that rounding times a bounded slope.
//
// THE NEAR BAND: pairs of one edge with |j - i| h < NEAR_LENGTHS max(h, a)
// are their own classes of the routine (`Key::OwnApart`), each its own
// fill's bits. On the #1971 hairpin, whose bridge is one edge of 21
// segments of 95 um on a 1 mm radius (every pair of it within a radius),
// sharing the bridge's pairs, whose own values differ by rounding (4e-16 of
// J), moved Zin 2.5e-8; with the radius in the rule the deck moves 2.8e-10
// (`test_bs2_census_same_edge_2063.py`). On a wire thinner than its
// segments the band is |j - i| <= 3.
//
// NEAR pairs of two edges, |m| < NEAR_LENGTHS max(h_i, h_j, a_i) (touching
// segments at a kink, a junction or a `feed_break` break, and their
// neighbours), are not on the general key: as razor's
// (`_razor_pair_reuse_core.h`, the hairpin), their values carry the
// near-singular part of the off-edge kernel the basis sums cancel, so a
// quantum of rounding is too much. THE NEAR KEY (momwire#2407) keys them on
// the EXACT bits of their invariants (m.m, m.A, m.B, A.B, a zero's sign
// folded) and of their two lengths: a class holds only pairs the census
// reads as one pose to the bit, as a translate along an axis the elements
// share is (a broken array's elements, each its own near pairs at its
// break, which were their own classes in every element). In the image
// block they stay their own classes.
//
// TIER TIES, a centre distance within TIE_REL of a ladder threshold
// (`_bspline_fill_core.cpp`'s TIE_REL, the same 1e-9), could take the other
// tier from their representative. THE TIER TAG (momwire#2407) keys a tie of
// the direct block on its own tier, read by the kernel's rule
// (`pair_tier_table`) on the kernel's arithmetic, so its class holds pairs of
// one tier. On a uniform wire cut by a `feed_break` break, the full segments
// either side sit a whole number of lengths apart, on the default ladder's
// 16.0, and were their own classes in every element. In the image block a
// tie stays its own class.
//
// EXCLUDED (their own classes, `Key::Own`): a near pair or a tie of the
// image block, a near pair whose invariants are not finite, a tie past
// 254 tiers.
#pragma once

#include "_pair_reuse_core.h"

#include <complex>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mw {
namespace bspline {
namespace reuse {

using cd = std::complex<double>;
using Plan = pair_reuse::Plan;
using Group = pair_reuse::Group;

// The key's relative resolution in bits: razor's, for razor's reason
// (coordinate rounding of congruent segments placed by rotation is ~2^-45 of
// a pair's distance, so 48 bits would split them across quanta).
constexpr int KEY_BITS = 40;
// Pairs nearer than this many kernel scales are their own class.
constexpr double NEAR_LENGTHS = 4.0;
// Centre distances within this of a ladder threshold, relative, are their
// own class.
constexpr double TIE_REL = 1e-9;
// Observer rows per representative evaluation call, at most.
constexpr int REP_ROWS = 16;
// Segments past which a plan declines: an observer-by-source offset of the
// largest deck must fit the int32 the groups store.
constexpr int64_t MAX_SEGS = 46340;
// The lengths' resolution in bits (the key's `length_type`; 0 keys them
// exactly): a step of 2^-44 of the length's power-of-two floor. The segments
// of a uniform edge differ in their last few bits (each length is formed
// from end points rounded at the structure's scale), so exact lengths split
// congruent pairs: on the 10-element Yagi with uniform cores the four
// lengths it has take 21 bit patterns per element, and the plan keeps
// 150,015 classes exact against 91,866 at 44 bits. A member's lengths then
// err by at most 2^-45 relative, far under the 2^-40 of h that moved
// razor2p's 137 kHz loop (`_razor_pair_reuse_core.h`): measured over the
// stage's deck set, free, PEC and Sommerfeld, EK on and off, the worst
// |dZin|/|Zin| is the same at 0 and 44 bits (6.6e-14 / 6.9e-14; a 0.3 m loop
// at 137 kHz 1.4e-8 both, where its off fill moves 5e-7 translated 3.7 m).
constexpr int LENGTH_BITS = 44;
// Segments below which the reuse steps aside, in the core's words ("too few
// segments to repay the plan (N < x)").
constexpr int64_t SMALL_DECK_SEGS = 200;
// The cache's tag for bs2's plans.
constexpr const char *BASIS = "bs2";

// What a class costs the kept plan, from the layout: one wavenumber's
// (d+1)^2 complex moments, its group entry and representative's code
// (`pair_reuse::class_bytes`) and at most one row and one source in its
// group's lists. d = 2: 144 + 9 + 8 = 161 B.
int64_t kept_bytes_per_class(int degree);
// THE ALLOWANCE (momwire#2123): 4 B a pair for the class map plus
// `kept_bytes_per_class` per class the 4/3x cap allows, `pair_reuse::plan_allowance`
// (84.5 B a pair at d = 2), or the TEST HOOK's bytes.
int64_t plan_allowance(const Plan &p, int degree);
void set_plan_allowance(int64_t bytes);  // TEST HOOK, <= 0 restores
void set_class_limit(int64_t classes);   // TEST HOOK, 0: the coding's only
void set_small_deck_segs(int64_t segs);  // TEST HOOK, < 0 restores
int64_t small_deck_segs();

// THE COST RULE (momwire#2249). A served plan swaps the fill's off-edge
// kernel calls for its groups' calls, every pair's moments for a copy of its
// class's, and each edge's same-edge block for its classes; it repays only
// where the kernel work it saves outweighs the rest. In kernel NODE PAIRS (a
// pair at quadrature order q costs q^2, its order the fill's ladder: centre
// distance over the longer length against the thresholds), per frequency,
//
//     served   = R + COPY_NODE_PAIRS N^2 + EDGE_NODE_PAIRS E
//     declined = K + EDGE_NODE_PAIRS E',
//
// R the groups' rectangles (`rep_evals`, at their orders); K what the fill
// without the plan sends through the kernel: the pairs of two edges where
// the tensor route splits its rows by edge (at most
// `_OFFEDGE_SPLIT_MAX_EDGES`), every pair otherwise (the whole-mesh call, and
// the chunked route's sweep, whose same-edge fixup follows). E counts the
// edges, each one the plan's same-edge routine evaluates; E' the tensor
// route's distinct edges (segments, h and radius: it copies an edge that
// repeats an earlier one, momwire#1772), or E on the chunked route, whose
// fixup runs per edge. A plan whose served estimate is not below its
// declined one declines (`repay_reason`).
//
// The constants are the sse2 executable's, measured on Rocketlake at 8
// threads (scratch/2249-bs2-reuse-slow): the kernel 4.85 ns a node pair,
// the fill's own call and the groups' alike (4.5-5.6 over the study's
// decks); the windowed assembly from class values 27 ns a pair over the
// tensor's (23-29), 5.6 node pairs; the same-edge routine about 125 us an
// edge of the study's short edges, either way (116-143), 26,000 node pairs.
// sse2's copies are the dearest against its kernel (avx2: about 7 ns a pair
// against 1.8-3.3 ns a node pair), so a plan served is served where it pays
// least. FREE SPACE only: over a ground the plan also serves the image block
// and the Sommerfeld remainder, whose savings the rule does not count.
constexpr double COPY_NODE_PAIRS = 5.6;
constexpr double EDGE_NODE_PAIRS = 26000.0;
// The rule's counts of a plan, taken by its census: free space and the
// ladder's orders given (`counted`), else none.
struct FillCost {
    bool counted = false;
    int64_t pairs = 0;        // N^2
    int64_t kernel_all = 0;   // every pair at its order, node pairs
    int64_t kernel_off = 0;   // the pairs of two edges
    int64_t kernel_reps = 0;  // the groups' rectangles
    int64_t edges = 0, edge_kinds = 0;
};
FillCost fill_cost(const Plan &p);
// Why `p` does not repay on its route, or "": the tensor route (`tensor`)
// splitting its rows by edge (`off_edge_only`), or the chunked route. The
// same function on both routes, so Python and the executables decline alike.
std::string repay_reason(const Plan &p, bool tensor, bool off_edge_only);
// TEST HOOK: false serves every plan the rule would decline, for the tests of
// the plan's own mechanics on decks too small to repay it (as the small-deck
// floor's hook); true restores. Read when a plan is asked for, not keyed.
void set_cost_rule(bool on);
bool cost_rule();
void set_length_bits(int bits);           // TEST HOOK, < 0 restores
int length_bits();

// What the plan reads; the arrays are C-contiguous and outlive the call.
struct Geometry {
    int64_t n = 0;                      // segments
    const double *seg_l = nullptr;      // (n, 3)
    const double *seg_r = nullptr;      // (n, 3)
    const double *a = nullptr;          // (n): each observer row's radius
    const int32_t *edge = nullptr;      // (n): the same-edge block it belongs to
    // (n): its edge's segment length as the same-edge routine reads it, the
    // static table's h = arc[1] - arc[0] (momwire#2063 step 3)
    const double *edge_h = nullptr;
    const int64_t *group_i = nullptr;   // (n) EK labels, or null (EK off)
    const int64_t *group_j = nullptr;   // (n), with group_i
    const double *b_src = nullptr;      // (n) EK source tube radii, or null (b = a)
    std::vector<double> thresholds;     // the pair-order ladder's ratios
    // The ladder's quadrature orders, the base order first (one more than
    // `thresholds`), for THE COST RULE's counts; empty counts nothing and the
    // rule then serves every plan.
    std::vector<int64_t> orders;
    int degree = 2;
    // THE IMAGE BLOCK (momwire#2063 step 2a), or null for none: the sources'
    // end points mirrored in the ground plane, (n, 3) each, as the image fill
    // hands them to the kernel, and each segment's own-image mode (`ImageMode`).
    const double *img_l = nullptr, *img_r = nullptr;
    const int8_t *img_mode = nullptr;   // (n), with img_l
};

// THE IMAGE BLOCK. bs2's image moment of observer o against source s is the
// off-edge kernel on o against the MIRRORED segment M(s), on the direct
// fill's ladder and EK labels (`_image_fill_ladder`, `_ek_axis_labels`:
// one label for every segment, real or mirrored, and b_j the source's own
// radius either way). So the pair (o, M(s)) is to the kernel a pair of
// segments like any other, and the direct key's rigid invariants of it are
// its complete ones: block 1 keys (o, M(s)) with the direct key, in the
// direct block's class space (razor2p's n_blocks = 2), and an image pair may
// take a direct pair's value. The value is the plane-blind moments; every
// plane-dependent factor (PEC's -Mt tangent dot and the -1, refl-coef's
// Fresnel dyad, the Sommerfeld image's C2) is the pair's own weight, applied
// at assembly (`image_tile`). A rigid key on WEIGHTED entries would be wrong
// over refl-coef, whose weights read the pair's tilt to the plane.
//
// A segment against its own edge's image is keyed like any other image pair
// (`Keyed`): the image fill sweeps it with the off-edge kernel. A grazing
// edge's (`OwnPairs`) has the near-image fixup subtract the sweep's own
// moments of it (momwire#631), so each pair is its own class and its value
// its own fill's bits.
enum ImageMode : int8_t { Keyed = 0, OwnPairs = 2 };
//
// A LEVEL EDGE's own image pairs (momwire#2180) key on the edge instead, as
// the direct block's same-edge pairs do (step 3): under the general key a
// long uniform wire's pairs of one offset split by their lengths' last bits
// (the 3.5-wavelength long wire's 2,507 segments take 9 length patterns,
// spread 2^-41, past LENGTH_BITS), 132,831 classes for its 2,507 offsets.
// An edge is level when its every segment is keyed, its length is within
// 2^-40 of the edge's h (`edge_h`), and its end points' heights differ from
// the first segment's by at most 2^-44 of the edge's image distance 2H (the
// first segment's centre to its mirror's), 2H > 0. To that rounding the image pair
// (o, M(s)) of such an edge is a pair of parallel segments of length h,
// offset (s - o) h along the edge and 2H across it: the key is the
// IMAGE EDGE MARK (the routine bit with w[0]'s bit 0, which neither other
// form sets), the EK eligibility, the radius and tube types, the edge's h
// exactly by type, the integer offset |s - o| with one reciprocity code bit,
// and 2H by `length_type`. The near and tie rules are the general key's,
// pair by pair. A class's value is the off-edge kernel's at its
// representative, the image fill's own moments of that pair.
//
// WHAT IT ACCEPTS: the members of a class are not bit-equal. The kernel
// forms each pair's lengths and nodes from its own end points, so pairs of
// one offset differ by their coordinates' rounding (on the long wire the
// moments of 400 pairs of one offset spread 5-7e-13 of |J|, 44 distinct
// values among pairs whose lengths are bit-equal); the general key already
// shares within its quanta (2^-40 of D^2, 2^-44 of h). A member takes its
// representative's value, an error of that rounding times the moments'
// bounded slope, as the direct same-edge key's arcs do; measured on the gate
// decks it stays inside bs2's registered drift (`_features.py`).
//
// TEST HOOK (the adversarial gate): 1 keys block 1 on the source's UNMIRRORED
// direction (the image's z-flip dropped from the key only), 2 drops 2H from
// the image edge key (level edges at different heights then share a
// class), 3 takes a sloped edge as level, all of which no correct plan
// does; 4 keeps every image pair on the general key (0.99.0's plan). Plans
// are keyed on it.
void set_image_key_probe(int probe);
// TEST HOOK (the adversarial gate, momwire#2063 step 3): 1 keys same-edge
// pairs with the general key, near and tie rules included, and without the
// routine bit, which no correct plan does: a same-edge pair and a pair of two
// collinear edges at the same offset then share a class, whose routine is
// its representative's. Plans are keyed on it.
void set_routine_probe(int probe);
// TEST HOOK: the same-edge near rule's lengths in place of NEAR_LENGTHS (< 0
// restores). Plans are keyed on it.
void set_same_edge_near_lengths(double lengths);
// TEST HOOK (momwire#2407): bit 1 keeps every near pair of two edges its own
// class (no NEAR KEY), bit 2 every tier tie (no TIER TAG); 3 is the plan
// before momwire#2407, 0 restores. Plans are keyed on it.
void set_own_rule_probe(int probe);
// Whether `p` has the image block.
bool has_image(const Plan &p);

// The plan for `g`, from the process's cache or built: one family, "direct",
// n x n, one code bit (reciprocity), over one block, or two with the image. Never null; a deck the census does not serve comes
// back DECLINED with the reason. `built` says whether this call ran it.
std::shared_ptr<const Plan> plan_for(const Geometry &g, bool *built = nullptr);

// TEST HOOK (the stage's ExternalClasses sub-gate): a plan whose classes are
// `cls` (n x n, each class's pairs one value; numbered 0..C-1, any order),
// with its groups. Not cached, not capped.
std::shared_ptr<const Plan> plan_of_classes(const int32_t *cls, int64_t n);

// The same-edge pairs of the plan (keyed apart) and their classes, and the
// near pairs its key left their own classes.
int64_t same_edge_pairs(const Plan &p);
int64_t same_edge_classes(const Plan &p);
int64_t near_pairs(const Plan &p);
// The image block's pairs on level edges, the image edge key's (each
// keyed so unless the near or tie rule leaves it its own class).
int64_t image_edge_pairs(const Plan &p);

// The moment window of observer rows r0..r1 against every source:
// out[((p * d1 + q) * (r1 - r0) + i) * n + s] = values[c * d1 * d1 + p * d1 + q]
// for pair (r0 + i, s) of class c. Copies only.
void gather(const Plan &p, int64_t r0, int64_t r1, const cd *values, int d1, cd *out);

// THE NEAR SAME-EDGE SINGLES (the near band above). The tensor fill takes
// their class values, the routine's own bits for the pair. The chunked fill
// takes them so too on a thin edge, but on an edge whose segments are
// shorter than its radius (h < a, the hairpin's bridge) it keeps them as the
// fill without reuse forms them, the sweep's off-edge moments in the window
// and the same-edge fixup's correction after, so a basis whose pairs are all
// near is summed as without reuse: the order of such a near block's
// cancelling sums is what the deck's Zin reads (the hairpin's tensor and
// chunked fills without reuse differ by 2.3e-8). Whether class c is a near
// single, each row's [lo, hi) BAND of them on such an edge (lo == hi: none),
// and out[(o - r0) * (c1 - c0) + (s - c0)] = 1 for the pairs of a window that
// are near singles.
bool near_same_edge(const Plan &p, int32_t c);
void same_edge_band(const Plan &p, int64_t o, int64_t &lo, int64_t &hi);
void near_same_edge_mask(const Plan &p, int64_t r0, int64_t r1, int64_t c0, int64_t c1, uint8_t *out);

// momwire#2166: the direct family's window as a source for the fused
// assembly (`assemble_Z_bspline_windowed_tiles`, `_bspline_core.h`), so the
// window is never written whole: every pair (o, s), the same-edge pairs
// among them, is its class's value, transposed under reciprocity, the
// window `gather` writes, bit for bit; except, with `own`, a near same-edge
// single (o, s) of rows [r0, r1) in its row's band [lo, hi), which is
// own[(pq * (r1 - r0) + o - r0) * bw + s - lo[o - r0]] (the sweep's own
// moments, the chunked fill's).
struct Window {
    const Plan *plan = nullptr;
    const cd *values = nullptr;  // (classes, d1, d1)
    int d1 = 3;
    const cd *own = nullptr;      // (d1^2, r1 - r0, bw), or null
    const int64_t *lo = nullptr;  // (r1 - r0), with own
    const int64_t *hi = nullptr;  // (r1 - r0), with own
    int64_t r0 = 0, r1 = 0, bw = 0;
};
// Throws unless `w` is one of the above (the tile source cannot: it runs
// inside the assembly's parallel region).
void check_window(const Window &w);
// out[(pq * nr + io) * nc + is] for rows[io] (in [r0, r1) with `own`), cols[is] in [0, n).
void window_tile(const Window &w, const int64_t *rows, size_t nr, const int64_t *cols, size_t nc, cd *out);
// The same values split: out[((2 pq + part) * nr + io) * nc + is], part 0
// the real and 1 the imaginary (`assemble_Z_bspline_windowed_tiles_split`).
void window_tile_split(const Window &w, const int64_t *rows, size_t nr, const int64_t *cols, size_t nc,
                       double *out);
// TEST HOOK (the adversarial gate): 1 copies a reciprocal member as its
// class's value untransposed, which no correct fill does, so a test can
// show the fused path is the one that ran and that its gates see it.
void set_window_probe(int probe);
int window_probe();

// The image block's window as a source for the weighted fused assembly
// (`assemble_Z_bspline_weighted_windowed_tiles`): every pair (o, s) is its
// class's block-1 value, transposed under reciprocity.
struct ImageWindow {
    const Plan *plan = nullptr;
    const cd *values = nullptr;  // (classes, d1, d1)
    int d1 = 3;
};
void check_image_window(const ImageWindow &w);
void image_tile(const ImageWindow &w, const int64_t *rows, size_t nr, const int64_t *cols, size_t nc, cd *out);

// THE SOMMERFELD REMAINDER BY PLANE INVARIANTS (momwire#2063 step 2b): its
// own family and its own plan, of segment pairs. The fused kernel's moments
// of observer segment o against source segment s,
//
//     Jf[p, P] = sum_{qi, rj} W[p, o, qi] t_o . F(x_qi, x'_rj) . t_s W[P, s, rj],
//
// read F through the grid at each node pair's horizontal separation rho and
// height sum hh = (z - z_g) + (z' - z_g), and project it on the two
// tangents in the pair's horizontal frame (`proj_project`: the azimuth of
// each tangent about the separation); W reads only each segment's length h
// (and the rule, one for the whole fill). With m the centre difference, A
// and B the two segments' vectors (r - l) and s, s' the nodes' offsets from
// the centres, a node pair's horizontal separation is m_h + s A_h - s' B_h
// and its height sum S + s A_z + s' B_z, S the centres' height sum. So the
// pair's complete invariants under the motions that keep the plane --
// horizontal translations, rotations about a vertical axis and reflections
// in vertical planes (the dyad is a tensor of the plane's symmetry group,
// and the projection reads the tangents' dots with the separation) -- are
// the horizontal Gram words m_h.m_h, m_h.A_h, m_h.B_h, A_h.B_h, the vertical
// parts A_z, B_z, the height sum S and the two lengths h_o, h_s (|A_h| and
// |B_h| follow from h and A_z). NOT a vertical motion: S moves with it, and
// the grid reads S; nor the plane's own mirror, which the image key uses.
// The value is a smooth function of these words wherever the grid is (the
// Gram words are the O(2) invariants' generators), so a member's error is
// its words' rounding times the value's slope.
//
// THE KEY quantises the Gram words on a step of 2^-KEY_BITS of D^2 and A_z,
// B_z, S on 2^-KEY_BITS of D, D a lower bound on the pair's distance to the
// image, hypot(|m_h| - (|A_h| + |B_h|) / 2, S - (|A_z| + |B_z|) / 2) (each
// part floored at 0) floored to a power of two: the grid's argument r1 =
// hypot(rho, hh) >= D at every node pair, so a member's r1 errs by at most
// ~2^-KEY_BITS of r1. h_o, h_s enter by `length_type`, as in the direct key.
//
// RECIPROCITY (one code bit): the remainder dyad is reciprocal, so the pair
// read from the source's side is the transpose, Jf[P, p](s, o) =
// Jf[p, P](o, s) -- always, the remainder reading no radius. Each pair keys
// on the smaller of its two forms (lengths swapped, m -> -m: m.A <- -m.B,
// m.B <- -m.A, A_z <-> B_z), and the kernel transposes a member whose form
// differs from its representative's: a copy.
//
// OWN CLASSES (`Key::Own`, each pair its own single, filled by the kernel's
// walk as without reuse): pairs nearer than NEAR_LENGTHS max(h_o, h_s),
// centre to centre or D (the same-segment pairs among them), and the pairs
// whose remainder order is raised (momwire#1189's list, `raised`): their
// base-order value is the walk's own, so the later correction, which
// subtracts the pair's own base moments, lands on the bits it always did.
//
// THE CAP counts the unordered pairs, n (n + 1) / 2: the walk already forms
// each node pair's grid read once for both orders, so reciprocity alone is
// no saving here, and a deck with nothing else to share declines.
//
// THE CAP IS THE COST RULE (momwire#2159, B20). Priced as #2249 prices the
// direct plan, in the walk's unordered segment pairs U: declined = U, served
// = 0.93 C + W + 0.09 n^2, C the shared classes (each evaluated once, at its
// representative), W = (singles + n) / 2 the unordered pairs the walk still
// forms, 0.09 a served ordered pair's copy. Fitted on Rocketlake, sse2, one
// thread, invented Sommerfeld decks at base order 3, where a copy is dearest
// against the kernel's q^2 node pairs (scratch/b20-remainder-cost): within
// 3 % on the seven decks of 1.38-1.47x compression, ratios 0.79-0.83 (8
// threads: 0.69 C + W + 0.16 n^2). Inside the cap, C + singles <= 3 U / 4,
// so served <= 0.93 * 0.75 U + 0.18 U = 0.88 U: every plan the cap passes
// repays its fill, and a plan the rule would decline is one the cap
// declines. So the remainder has no rule of its own beyond the cap; what
// #2272's rule adds is THE SAMPLE: a deck the cap declines pays a whole
// census to learn it (the invented 1,241-segment sloped-wire deck: 45 ms,
// 8.6 % of its first solve), and a fixed draw (`pair_reuse::sample`, the
// census's own key) bounds the classes from below first. Where that bound
// already passes the cap, the plan declines with the cap's own sentence
// before any census: a lower bound, so only a plan the census would also
// decline. The draw is 16 sqrt(n^2) pairs (at most SAMPLE_DRAWS), so a
// deck whose only repeat is reciprocity still expects about 256 collisions;
// it costs 0.8 ms at 753 segments and 2.3 ms at 2,461, at 8 threads, where
// the census it skips costs 12 ms and 219 ms (that deck: 47 ms -> 1.2 ms).
// It runs only from 480,000 pairs (n >= 693); below, the census is cheap and
// runs as before. Under the cost rule's switch, as #2254's, and the plan is
// keyed on it.
//
// THE GRID'S REGION BREAKS. The interpolant is continuous across a stencil
// shift inside a region (a 4-point Lagrange rule through the node it
// shifts at) and past the table's edge (the continuation is anchored on the
// edge value), but not in general across the region breaks (r1 at r_break
// and r_near, theta at th_split), where two tables meet at their
// interpolation error: a radial break is a shared node row only where both
// tables' radial steps land on it, and the theta split joins tables of
// different radial steps (measured: a member across the split that took its
// representative's table moved Z 4.7e-10 of its largest entry, 8.8e-17
// under the rule, `test_bs2_remainder_plane_reuse_2063.py`).
// The breaks move with the frequency and the plan does not, so the tie rule
// is the kernel's, per fill: a class whose representative has a node pair
// within `somm_core::remainder_tie_rel()` (1e-9) of a break is left to the
// walk, member by member (`RemainderCounts::tied`). A member's r1 and theta
// sit within ~2^-KEY_BITS of its representative's, far inside 1e-9, so every
// class the kernel serves has each of its members' node pairs in its
// representative's region.
struct RemainderPlanGeometry {
    int64_t n = 0;
    const double *seg_l = nullptr, *seg_r = nullptr;  // (n, 3)
    const double *h = nullptr;                        // (n): the lengths W reads (`h_per_seg`)
    double ground_z = 0.0;
    // The raised pairs, ordered (both orders listed), as flat o * n + s.
    const int64_t *raised = nullptr;
    int64_t n_raised = 0;
    int degree = 2;
};
// The plan for `g`, from the process's cache (keeping the newest two, the
// direct plan beside it) or built: one family, "remainder", n x n, one code
// bit, one block; each class's representative is kept (`rep_flat`). Never
// null; DECLINED with the reason when the census does not serve (the cap,
// the allowance: the direct family's per-class allowance, which its values,
// code and representative fit).
std::shared_ptr<const Plan> remainder_plan_for(const RemainderPlanGeometry &g, bool *built = nullptr);
// TEST HOOK (the adversarial gate): 1 keys without the height sum, 2 on the
// tangents' fixed-frame components (m.m and A_h, B_h as they lie) instead of
// their dots with the separation, 3 on the centres' height DIFFERENCE in
// place of the sum (a vertical shift keys alike). No correct plan does any.
// Plans are keyed on it.
void set_remainder_key_probe(int probe);
int remainder_key_probe();
// The plan's class map as the remainder kernel reads it
// (`somm_core::PairReuse`'s class route).
struct RemainderClasses {
    int64_t n = 0, classes = 0;
    const int32_t *map = nullptr;       // (n * n): class << 1 | code
    const int64_t *rep_flat = nullptr;  // (classes)
    const uint8_t *rep_code = nullptr;  // (classes)
    const uint64_t *single = nullptr;   // (classes + 63) / 64 bits: a pair the key left its own class
};
RemainderClasses remainder_classes(const Plan &p);
// The fill report's wire map of the remainder: (W, W, 3) computed, reused,
// 0, a class's first pair computed, its others reused, and every pair of a
// single or of a class the fill left to the walk (`tied`, (classes) bytes,
// or null) computed.
void remainder_wire_map(const Plan &p, const uint8_t *tied, const int32_t *wire_of_seg, int64_t n_wires,
                        int64_t *out);

// The fill report's wire map (momwire#2016, `pair_reuse::wire_map`): block
// `block`'s (W, W, 3) count of computed, reused and near pairs. A class is
// computed at its first pair, block 0 first, so an image pair of a class a
// direct pair opened counts reused.
void wire_map(const Plan &p, const int32_t *wire_of_seg, int64_t n_wires, int64_t *out, int block = 0);

pair_reuse::Counters cache_counters();
void clear_cache();

}  // namespace reuse
}  // namespace bspline
}  // namespace mw
