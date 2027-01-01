// momwire#1517 step 1: the NEC-5 seam's run half and
// printout for bspline (bs2) in C++ -- the engine-neutral run half and writer
// (`_nec5_printout_core.h`) with the B-spline basis' answers to what the
// solver is asked:
//
//   * `seam()`: bs2's structure half (`_nec5_bspline_seam_core.h`), whose
//     `build` makes the constructor's front half;
//   * `solve`: `BSplineSolver.compute_port_solution` on the dense free-space
//     route -- `_build_J_blocks`, `_assemble_Z`, `_solve_with_kcl_ports`
//     and `Y = B.T @ X` (`_bspline_fill_core.h`);
//   * the readouts: `currents_at_knots` / `current_slopes` (the spline
//     expansion at the knots or at given arcs), the knot walk over the
//     caller's wires and the spline SAMPLER at the walk's subdivided arcs,
//     and `wire_loss_power` (0: a loaded deck declines in the seam).
//
//     mw::nec5::PrintoutResult r = mw::nec5::bspline_printout(
//         latin1_text, "bs2", stamp, lapack, sym_lapack, numpy);
//
// `numpy.dsyrk` must be set (the assembler's `tangents @ tangents.T`).
#pragma once

#include "_bspline_fill_core.h"
#include "_mw_nd_recycle.h"
#include "_nec5_bspline_seam_core.h"
#include "_nec5_printout_core.h"
#include "_razor_solve_core.h"

#include <memory>
#include <string>
#include <vector>

namespace mw {
namespace nec5 {

// `compute_port_solution()` over one built front (`BSplineSeamEngine::
// build`): the fill (dense, chunked or buried), the exact-kernel correction,
// the ground's image and Sommerfeld remainder, the loading, then the KCL
// port solve. Shared by the NEC-5 engine below and the NEC-4.2 slot's
// (`_bspline_nec4_run_core.h`, momwire#1607 Phase C); `Z_out` / `B_out`, when
// given, receive the operator and the port columns the solve takes (the
// gates' arrays). A front the C++ does not serve throws PrintoutDecline.
// `sweep_shared`: the front is one frequency of a stepping FR (or a sequence
// run, `Prepared::sweep_shared`), served as `_serve._port_solution` serves
// one with a sweep state.
Solved bspline_solve_front(const BSplineFront &fr, const razor::Lapack &lapack, const bspline::SymLapack &sym,
                           const NumpyLinalg &np, std::vector<cd> *Z_out = nullptr,
                           std::vector<double> *B_out = nullptr, bool sweep_shared = false);

class BSplinePrintoutEngine final : public PrintoutEngine {
  public:
    BSplinePrintoutEngine(const razor::Lapack &lapack, const bspline::SymLapack &sym,
                          const std::string &basis = "bs2")
        : seam_(basis), lapack_(lapack), sym_(sym) {}
    const SeamEngine &seam() const override { return seam_; }
    Solved solve(const Prepared &p, const NumpyLinalg &np) override;
    void release(Prepared &p) override;
    std::vector<std::vector<cd>> currents_at_knots(const Prepared &p,
                                                   const std::vector<cd> &coeffs) const override;
    std::vector<std::vector<cd>> current_slopes(
        const Prepared &p, const std::vector<cd> &coeffs, const std::vector<std::vector<cd>> &knots,
        const std::vector<std::vector<double>> &centres_per_piece) const override;
    std::vector<WireWalk> wire_walk(const Prepared &p) const override;
    std::unique_ptr<CurrentSampler> sampler(const Prepared &p, const std::vector<cd> &coeffs,
                                            const std::vector<std::vector<cd>> &knots) const override;
    bool far_integrates(const Prepared &p) const override;
    double wire_loss_power(const Prepared &p, const std::vector<cd> &coeffs,
                           double omega) const override;
    double solver_omega(const Prepared &p) const override;
    double eps0() const override;

  private:
    BSplineSeamEngine seam_;
    const razor::Lapack &lapack_;
    const bspline::SymLapack &sym_;
    // The solves' large arrays, one frequency's memory handed to the next
    // (momwire#2256 item 4, `_mw_nd_recycle.h`): installed around `solve`
    // when no host is (the standalone executable).
    nd::RecyclingHost recycle_;
};

PrintoutResult bspline_printout(const std::string &latin1_text, const std::string &basis,
                                const EngineStamp &stamp, const razor::Lapack &lapack,
                                const bspline::SymLapack &sym, const NumpyLinalg &np,
                                std::vector<RunArrays> *arrays = nullptr,
                                bool open_end = false);

}  // namespace nec5
}  // namespace mw
