// razor2p's `bend_exact_kernel` (momwire#2494) for the Python-free route the
// executables run: `_bend_exact_kernel.build_plan` (the geometry-only half:
// observers, the selected (observer, source) pairs, each pair's terms of the
// fill algebra) and `RazorSolver._add_bend_exact_kernel` (per wavenumber:
// the pairs' exact moments less the fill's own, assembled into Z), on the
// free-space block after the coaxial correction, wherever that correction
// runs. The pair moments are `_bend_exact_kernel_inline.h`, the text the
// extension's `bend_exact_kernel_moments` compiles; the base moments are the
// fill's own `seg_moments`, as `base_moments` reads them through
// `_seg_moments`.
//
// Scope: the front's (`_razor_front_core.h`): razor2p's two-point path rule,
// so the observers are the segment centroids (`_observers` with on_cent), and
// a real k. On a buried deck it runs on each medium's own front
// (`_razor_buried_core.cpp`: `medium_part`, `fill_part`), as Python's
// `_add_bend_exact_kernel(chop=, medium=, eps=)` does: a chopped row's ghost
// wing takes no T2 term, and the below medium's correction is at Re(k_m)
// under its c_A and c_Phi (`ExactMedium`), on the reduced kernel's base.
#pragma once

#include <complex>
#include <cstdint>
#include <memory>
#include <vector>

namespace mw {
namespace razor {

class Front;
struct ExactMedium;
using cd = std::complex<double>;

// One window of `build_plan`'s `windows`: the pairs [e0, e1) of a run of
// _WINDOW consecutive observers, their observers and sources (ascending)
// and each pair's place in those.
struct BendWindow {
    int64_t e0 = 0, e1 = 0;
    std::vector<int64_t> obs_u, o_inv, src_u, s_inv;
};

struct BendPlan {
    int64_t n_pairs = 0;
    // The pairs in (observer, source) order: observer po (a segment: the
    // observers are the centroids), source pj, the observer's axial offset
    // from the source's start negated (c), the source's length, the
    // observer ring radius a1 = hypot(rho, a_obs), the source radius a2 and
    // the region weight.
    std::vector<int64_t> po, pj;
    std::vector<double> c, h, a1, a2, w;
    // The terms: pair, row m, column n, the T1 and T2 weights, rising wing.
    std::vector<int64_t> t_p, t_m, t_n;
    std::vector<double> t_A, t_P;
    std::vector<uint8_t> t_rise;
    // Each Z entry the terms reach once (ascending m * n_basis + n), and
    // its terms in term order: z_ord[z_ptr[i] .. z_ptr[i + 1]) for entry i.
    std::vector<int64_t> z_hit, z_ptr, z_ord;
    // `_dedup`: one pair per quantised (c, h, a1, a2), the first met, and
    // each pair's representative's place in u_first.
    std::vector<int64_t> u_first, u_inv;
    std::vector<BendWindow> windows;
};

// `build_plan` over a built front's geometry (no wavenumber).
void build_bend_plan(const Front &front, BendPlan &plan);

// `plan_for`: the plan of this front's geometry, from a process-wide store
// of the last few, keyed on every array the plan reads. A frequency sweep
// builds one front per frequency over one geometry, and the executable's
// structure pass (`largest_solve`) builds them once more before the answer
// does; each of those takes the one plan.
std::shared_ptr<const BendPlan> bend_plan_for(const Front &front);

// Z (column-major, n_basis x n_basis) += the plan's correction at the
// front's k, or at `medium`'s (a buried deck's below fill),
// `_add_bend_exact_kernel`'s arithmetic; nothing when the plan has no pair.
void add_bend_correction(const Front &front, const BendPlan &plan, cd *Z, uintptr_t cancel_flag,
                         const ExactMedium *medium = nullptr);

// `_bend_exact_kernel.STATS`, this copy's process totals: corrections
// applied, pairs corrected, unique pair moments evaluated. The executables'
// MW_EXE_TIMES gate line reads them, so a test can tell the route ran.
struct BendCounts {
    long long corrections = 0, pairs = 0, evaluated = 0;
};
BendCounts bend_counts();

}  // namespace razor
}  // namespace mw
