// The point-gap advisory (`momwire._point_gap`, momwire#2496) as the
// no-Python executables raise it (momwire#2539): the rule, the text and, per
// answer, the lines the launcher would print on stderr. `_point_gap.py` has
// the rule's reasons and its numbers; this is its copy, held to the
// launchers' own lines by tests/test_standalone_point_gap_2539.py.
//
// The two run halves call `advise` where Python's do, after the source rows
// are computed: `_nec5_printout_core.cpp`'s `finish` (`_serve._advise_point_
// gaps`) and `_nec4_run_core.cpp`'s `solve_group` (`_portal._advise_point_
// gaps`; the NEC-4.2 slot's and the NEC-2 portal's). It only reads. Nothing
// is recorded unless an executable's answer is running (`Armed`), so the
// cores the Python extension compiles from the same sources record nothing.
//
// Header-only, as `_served_note.h`: each copy of a route (`mw`, and `mws` by
// `-Dmw=mws`) keeps its own ledger, read by route.h's `take_advisories`.
#pragma once

#include "_py_text.h"

#include <cmath>
#include <complex>
#include <string>
#include <utility>
#include <vector>

namespace mw {
namespace point_gap {

// `_point_gap.EPS0`, `KAPPA_FREE`, `KAPPA_PEC_BASE`, `BAR`
constexpr double EPS0 = 8.8541878188e-12;
constexpr double KAPPA_FREE = 4.0;
constexpr double KAPPA_PEC_BASE = 8.0;
constexpr double BAR = 0.02;

enum class Situation { free, base, buried };

// What is under the gap: nothing, a perfect plane, or a medium.
enum class Under { none, pec, medium };

struct Gap {  // `_point_gap.Gap`
    std::string label;
    double radius = 0;
    std::complex<double> impedance;
    Situation situation = Situation::free;
    std::complex<double> eps_r{1.0, 0.0};
};

// `_point_gap.situation(height, seg_length, ground)`, into `gap`.
inline void place(Gap &gap, double height, double seg_length, Under under, std::complex<double> medium) {
    if (under == Under::pec) {
        if (-1e-9 <= height && height <= 1.0001 * seg_length) gap.situation = Situation::base;
    } else if (under == Under::medium && height < 0.0) {
        gap.situation = Situation::buried;
        gap.eps_r = medium;
    }
}

inline double magnitude(std::complex<double> z) { return std::hypot(z.real(), z.imag()); }

inline double coefficient(const Gap &gap) {
    return (gap.situation == Situation::base ? KAPPA_PEC_BASE : KAPPA_FREE) * magnitude(gap.eps_r);
}

inline double effect(const Gap &gap, double omega) {
    return magnitude(gap.impedance) * coefficient(gap) * omega * EPS0 * gap.radius;
}

// `_point_gap.message`. Its text must not hold the word the no-Python build
// is grepped for.
inline std::string message(double value, const Gap &gap, double freq_mhz, int n_firing) {
    const auto g = [](double x, int n) { return ::mw::pytext::py_format_g(x, n); };
    const std::string imag = g(gap.impedance.imag(), 5);
    std::string where;
    if (gap.situation == Situation::base)
        where = " It is a base feed on a perfect ground, where the gap and its image act as one gap, so the "
                "coefficient is 8 w eps0 a.";
    else if (gap.situation == Situation::buried)
        where = " It is buried, so the coefficient carries the soil's permittivity: 4 w eps a, |eps_r| " +
                g(magnitude(gap.eps_r), 3) + ".";
    std::string others;
    if (n_firing > 1)
        others = " " + std::to_string(n_firing - 1) + " other point-gap feed" + (n_firing > 2 ? "s do" : " does") +
                 " the same.";
    return "point-gap feed on thick wire: " + gap.label + ", radius " + g(gap.radius * 1e3, 3) + " mm, reads Z = " +
           g(gap.impedance.real(), 5) + (imag[0] == '-' ? "" : "+") + imag + "j ohm at " + g(freq_mhz, 6) +
           " MHz. A zero-width gap's capacitance grows by about " + g(coefficient(gap), 3) +
           " w eps0 a for each e-fold the segments at it shrink, which here moves Z by about " +
           g(100.0 * value, 2) + " %." + where + others +
           " On wire this thick the point-gap answer depends on the engine's gap convention (engines differ by "
           "about that much at the same mesh) and does not converge as the mesh is refined. For an answer that "
           "converges, and that every engine agrees on, model a finite drawn gap: sources on several adjacent "
           "segments across a gap of fixed width, each driven with its share of the voltage, the gap's Z being "
           "the total voltage over the current; or compare engines at the same drawn gap. Advisory only: nothing "
           "is changed or refused (momwire#2496).";
}

struct Ledger {
    int armed = 0;
    // `_shell.advisory_text` of each advisory, in order; an empty one is
    // where the launcher's once-only display memory is forgotten
    // (`forget`).
    std::vector<std::string> lines;
};

inline Ledger &ledger() {
    static Ledger l;
    return l;
}

// An executable's answer: advisories are recorded from here to the end of
// scope, and stay for `take`.
struct Armed {
    Armed() {
        if (ledger().armed++ == 0) ledger().lines.clear();
    }
    ~Armed() { --ledger().armed; }
    Armed(const Armed &) = delete;
    Armed &operator=(const Armed &) = delete;
};

inline bool armed() { return ledger().armed > 0; }

inline std::vector<std::string> take() {
    std::vector<std::string> out;
    out.swap(ledger().lines);
    return out;
}

// `_point_gap.warn(gaps, omega, freq_mhz, memo)`: the worst gap at or over
// the bar, once per `spoken` (one deck's memory).
inline void advise(const std::vector<Gap> &gaps, double omega, double freq_mhz, bool &spoken) {
    if (!armed() || spoken) return;
    const Gap *worst = nullptr;
    double best = 0.0;
    int firing = 0;
    for (const Gap &gap : gaps) {
        if (!std::isfinite(gap.impedance.real()) || !std::isfinite(gap.impedance.imag())) continue;
        const double e = effect(gap, omega);
        if (!(e >= BAR)) continue;
        firing++;
        if (worst == nullptr || e > best) {
            worst = &gap;
            best = e;
        }
    }
    if (worst == nullptr) return;
    spoken = true;
    ledger().lines.push_back("PointGapConvention: " + message(best, *worst, freq_mhz, firing) + "\n");
}

// A network was solved: Python's `MnaCircuit.solve` enters
// `warnings.catch_warnings`, after which a warning already shown at its
// location shows again. Only the NEC-2 portal's bare stdin form displays
// through that memory; the other forms keep their own per deck.
inline void forget() {
    if (armed()) ledger().lines.emplace_back();
}

}  // namespace point_gap
}  // namespace mw
