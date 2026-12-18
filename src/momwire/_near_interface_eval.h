// The designed near-interface tables as the crossing fill asks for them
// (`_near_interface.designed_tables` / `radius_tables` / `designed_rows`),
// with no Python (momwire#1512 B4).
//
// What decides the bits is not only the kernel (`_near_interface_core.h`,
// the column twin) but WHICH rows are evaluated fresh and how they group:
// a column's rule is converged for its smallest s = z - z', so a member's
// value depends on its column's membership. This is the Python route's
// contract, step for step:
//
//   * the asked rows' distinct triples in first-appearance order (-0.0 and
//     0.0 one key, the first appearance's floats kept);
//   * the fill's memo (`TripleMemo`, keys `row + 0.0`): hits return the
//     stored floats, the fresh rows are evaluated and inserted in order;
//   * fresh rows the fill's sheet plan names are interpolated from their
//     plane's / height's sheet (`PlaneSheet`, a function of the row alone);
//     the rest go to the twin grouped by (label, exact rho) in first-seen
//     order, members in first-seen order (`_column_blocks`);
//   * the sheet plan (`sheet_plan`, `_census`, `_plane_pays`): decided ONCE
//     per fill from the fill's node pairs.
#pragma once

#include "_near_interface_core.h"
#include "_py_text.h"

#include <array>
#include <complex>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ni_eval {

using cd = std::complex<double>;
constexpr int N_KEYS = 6;  // U, V, W, dzW, dzpV, dzpW
using Six = std::array<cd, N_KEYS>;

// A cone sheet's plan entry (`_cone_census`, momwire#1595 option A): the
// surface family z' = zf + beta * u, its fan [blo, bhi], its corner size d
// the observer heights it is tabulated at (sorted, distinct) and its fan
// correction's nodes a cell.
struct Cone {
    double zf, blo, bhi, d;
    std::vector<double> zs;
    int p_fan = 0;  // the fan correction's nodes a cell (0: a fan of one slope)
};

struct SheetPlan {
    std::vector<double> planes;           // sorted z' < 0
    std::vector<double> heights, depths;  // sorted z > 0, each one's reach
    std::vector<Cone> cones;              // in the census's order
    double fold = 0.0;                    // the cones' rows' fold radius
    // momwire#1860 L2 (`height_sheet_recal`): each height's snapped window
    // [lo, hi]; empty, the shipped plan, is `z == h`.
    std::vector<double> lo, hi;
    bool any() const { return !planes.empty() || !heights.empty() || !cones.empty(); }
};

// `sheet_plan(eps_t, k2, specs, wire_radius)`: specs are (above nodes, below
// nodes) pairs, (n, 3) row-major, z relative to the interface.
struct NodePair {
    const double *above;
    size_t n_above;
    const double *below;
    size_t n_below;
};
// What the census guarded and declined, in rows (`_SHEET_STATS`' keys of
// the same names), for a Python fill that plans through this route
// (momwire#2289); `cancel_flag` a CancelToken's int32, polled where the
// Python census polls (ni_core::Aborted).
struct PlanStats {
    int64_t guarded_rows = 0, declined_rows = 0, cone_declined_rows = 0;
};
SheetPlan sheet_plan(double k_p, cd k_m, const std::vector<NodePair> &specs, double wire_radius,
                     PlanStats *stats = nullptr, uintptr_t cancel_flag = 0);

// An open-addressing map from an exact triple's bits (each `x + 0.0`, so
// -0.0 and 0.0 are one key) to a dense index: what `_unique_rows` and the
// memo's dict decide, without a node allocation per key. Lookups are const
// and may run from several threads at once; inserts are single-threaded.
class TripleIndex {
  public:
    static constexpr uint32_t NONE = 0xFFFFFFFFu;
    TripleIndex() { rehash(1024); }
    // The index stored for `row`, or NONE.
    uint32_t find(const double *row) const;
    // The index stored for `row`; when absent, `v` is stored and returned
    // with `inserted` set.
    uint32_t find_or_insert(const double *row, uint32_t v, bool &inserted);
    size_t size() const { return n_; }
    // The heap the index holds (its slots and its keys).
    size_t bytes() const { return slots_.capacity() * sizeof(Slot) + keys_.capacity() * sizeof(Key); }
    void reserve(size_t n) {
        if (2 * n > slots_.size()) rehash(2 * n);
    }

  private:
    // A slot is 8 bytes (the hash's high half as a tag, the value); the key
    // bits live in keys_[value], read only on a tag match, so a probe walks
    // a table a quarter the size of one holding the keys.
    struct Slot {
        uint32_t tag, v;
    };
    struct Key {
        uint64_t a, b, c;
    };
    static uint64_t mix(uint64_t a, uint64_t b, uint64_t c);
    void rehash(size_t want);
    std::vector<Slot> slots_;
    std::vector<Key> keys_;
    size_t mask_ = 0, n_ = 0;
};

class CrossingCheb;

// One fill's memo (`ProductMemo` / `TripleMemo`): exact-triple keyed, with
// the fill's sheet plan and column cache.
class Memo {
  public:
    Memo();
    bool lookup(const double *row, Six &out) const;
    void insert(const double *row, const Six &v);
    // The stored value's index for `row` (NONE: absent, or a NaN row, which
    // never hits), and the value at an index.
    uint32_t find(const double *row) const;
    const Six &at(uint32_t i) const { return vals_[i]; }
    // `designed_index`'s fresh rows: the keys claimed (index = the value's
    // future position) before the values are appended in that order.
    TripleIndex &keys() { return idx_; }
    void append_values(const Six *v, size_t m) { vals_.insert(vals_.end(), v, v + m); }
    // Storage for the next m values, appended zeroed for the caller to write
    // in place: `append_values` without the caller's own copy of them
    // (momwire#1541). `room` more values are reserved beyond them, so that
    // many later appends do not reallocate (and copy) the whole memo.
    Six *grow_values(size_t m, size_t room = 0) {
        const size_t old = vals_.size();
        if (vals_.capacity() < old + m + room) vals_.reserve(old + m + room);
        vals_.resize(old + m);
        return vals_.data() + old;
    }
    SheetPlan plan;
    bool have_plan = false;
    std::unique_ptr<ni_core::ColumnCache> cache;
    // `crossing_cheb` on bs2's crossing serve: the fill's table, which then
    // takes every fresh row `designed_index` would hand `evaluate_fresh`
    // (`CrossingCheb::serve`); the memo, the plan and the cache are not read
    // for them. Not owned.
    CrossingCheb *cheb = nullptr;
    size_t size() const { return vals_.size(); }

  private:
    TripleIndex idx_;
    std::vector<Six> vals_;
};

// The evaluator: wavenumbers and the rule constants.
struct Evaluator {
    double k_p = 0;
    cd k_m;
    int n_threads = 0;  // `_table_threads()`; values do not depend on it
    uintptr_t cancel_flag = 0;
};

// `_unique_rows` over n asked points (rho already folded, z, z'): their
// distinct rows (-0.0 == 0.0) in first-appearance order, each the first
// appearance's floats, appended to `rows` (three per row) and, when `labels`
// is given, the first appearance's label to `lab`; inverse[i] the point's
// row. The memo-free `designed_tables` and the Python fill's C++ route
// (`_accel_aca.cpp`) dedup through it.
void unique_rows(const double *rho, const double *z, const double *zp, size_t n, const int64_t *labels,
                 std::vector<double> &rows, std::vector<int64_t> &lab, uint32_t *inverse);

// `designed_tables` over n asked points (rho already folded, z, z'), with
// optional per-point labels (`group_labels`): out is (n, 6).
void designed_tables(const Evaluator &ev, Memo *memo, const double *rho, const double *z,
                     const double *zp, size_t n, const int64_t *labels, Six *out);

// The same evaluation through a memo, each point answered as an index into
// it (`memo.at(idx[i])`): the values `designed_tables` copies out, without the
// copy. `n_threads` splits only the read-only memo lookups. `fresh`, when
// given, takes the call's fresh rows (m, 3) appended, exactly as they were
// handed to the evaluation, in their memo order (momwire#2380).
void designed_index(const Evaluator &ev, Memo &memo, const double *rho, const double *z,
                    const double *zp, size_t n, const int64_t *labels, uint32_t *idx,
                    int n_threads = 1, std::vector<double> *fresh = nullptr);

// `_point_radius_tables_folded` (momwire#1653): the point-observer family
// (POINT_KEYS) at m rows (m, 3) of (rho already folded, z, z'), out (m, 4):
// the rows on the plan's planes and heights from the point sheets, the rest
// exact through the point twin, grouped by rho. Memo-free, as the Python
// route is.
void point_tables(const Evaluator &ev, const SheetPlan *plan, const double *rows, size_t m, cd *out);

// `_evaluate_fresh` over distinct rows (m, 3): (m, 6).
// What `_evaluate_fresh` adds to `_SHEET_STATS` (momwire#2289, for a Python
// fill evaluating through this route): the rows the column twin took, the
// rows a sheet served, of those a height's, the sheets used (planes, heights
// and cones with rows in the call) and the rows a cone served.
struct FreshStats {
    int64_t exact_rows = 0, sheet_rows = 0, height_rows = 0, sheet_planes = 0, cone_rows = 0;
};
void evaluate_fresh(const Evaluator &ev, const double *rows, size_t m, const int64_t *labels,
                    const SheetPlan *plan, ni_core::ColumnCache *cache, Six *out, FreshStats *stats = nullptr);

// TEST-ONLY (momwire#1595 option A): one cone surface's table as the fills
// build it (`ConeSheet`), grown to u_max: its u cell edges and its values,
// [node][height][key].
void cone_table(double k_p, cd k_m, double d, double zf, double beta, double a,
                const std::vector<double> &zs, int p, double u_max, int n_threads,
                std::vector<double> &u_edges, std::vector<cd> &vals);

// momwire#1860's opt-in features on this C++ route (`momwire._features`).
// Two sets: what the run asked for (`requested_features`, written once by the
// executable from its environment before any deck is read) and what is on
// right now (`active_features`). The Python solvers turn these on only around
// their buried fill -- razor's `_assemble_Z_from_prepared`, bspline's
// `_compute_Z_operator_buried`, under `_near_interface`'s `*_scope`s -- so the
// C++ fills do the same with a `FeatureFill` over theirs, and whatever else
// this route evaluates (a buried near field, say) sees every one off. All
// false is the route before momwire#1860 bit for bit. Requested from the
// start: the default-on ones (`Feature.default`: factored_columns,
// height_sheet_recal, kcl_nullspace, crossing_above_rule, crossing_cheb), as
// in Python.
//
// Written by the thread that runs the fill, before any parallel region of
// it starts; the fill's worker threads only read it.
struct Features {
    // momwire#1849: the point-matched sinusoidal fill's complex-k field
    // tensor on the complex Galerkin fill's staged rows
    // (`sinusoidal_galerkin::point_field_tensor_cplx_staged`). Read from
    // `requested_features()` at the sinusoidal fill's two in-medium kernel
    // calls, as `SinusoidalSolver._field_tensor` reads its flag, not under a
    // `FeatureFill` (which would turn on the default-on levers that solver
    // never takes). Not in any executable's reach (`EXE_FEATURES`): reached
    // through the in-process hook (`sinusoidal_nec4_printout(features=)`).
    bool point_cplx_staged = false;
    bool factored_columns = false;    // L1: the twin's grid route (`mw899::Grid`)
    bool height_sheet_recal = false;  // L2: the recalibrated height census
    bool crossing_table = false;      // L5: the crossing rows from one table
    // B1: bspline's above x above rule on a crossing deck; on by default
    // since 2026-12-08 (momwire#2298, `default_requested`)
    bool crossing_above_rule = false;
    bool crossing_sheet_retune = false;  // momwire#1956: the sheets' build weights retuned
    // momwire#1898: bspline's junction rows eliminated before the factor.
    // Not a fill lever: `bspline::solve_ports` reads it from the REQUESTED
    // set at solve time, as `BSplineSolver` reads its flag at construction.
    // On by default (since 2026-11-28, `default_requested`); the nec5-bs2
    // and nec42-bs2 executables withdraw it under
    // MOMWIRE_X_KCL_NULLSPACE=0 (EXE_FEATURES).
    bool kcl_nullspace = false;
    // momwire#1454: the exact kernel's point moments as a k-series. Not a
    // near-interface lever either: the razor seam reads it into
    // `FrontInputs::exact_kernel_series`.
    bool exact_kernel_series = false;
    // razor2p's cross blocks from anchors across a sweep
    // (`_razor_crossing_core.h`, `set_band_plan`); not a near-interface lever
    // either: the crossing fill reads it from the active features.
    bool crossing_anchors = false;
    // The cross blocks from one crossing table a fill builds (`CrossingCheb`
    // below): razor2p's contracted directly (`_razor_crossing_core.cpp`),
    // bs2's through its memo (`Memo::cheb`, `_bspline_crossing_core.cpp`);
    // not a near-interface lever: each crossing fill reads it from the
    // active features. On by default since 2026-12-09 (`default_requested`),
    // on a fill inside its size scope (`crossing_cheb_in_scope`).
    bool crossing_cheb = false;
    // The one fill-reuse switch (momwire#1982, #2063 step 4). Not a
    // near-interface lever: carried here because this is where an
    // executable's requested features live, and each route reads it from
    // the REQUESTED set, as its solver reads `pair_reuse` at construction:
    // the point-matched sinusoidal fill's class map (`_sin_pair_reuse_core.h`,
    // momwire#1911), bs2's census and same-edge Toeplitz form
    // (`_nec5_bspline_printout_core.cpp`, momwire#2063, #1809), and razor2p's
    // fill-pair reuse (the razor seam's `FrontInputs::pair_reuse`,
    // momwire#1971). bs2's crossing serve also reads it from the ACTIVE set
    // (`main_split`, under the fill's `FeatureFill`): it keys the buried cross
    // family on the node-pair triple (momwire#2237 step 6,
    // `_crossing_fill._TripleKeys`), as `_main_split` does under
    // `CrossingContext.cross_keyed`. The executables request it with
    // MOMWIRE_X_PAIR_REUSE (standalone/momwire_razor2p.cpp); the in-process
    // hooks (`sinusoidal_nec4_printout(features=)`, `bspline_buried_stages`)
    // request it too.
    bool pair_reuse = false;
    // momwire#1847: the transmitted grid blended from frequency anchors
    // (`somm_trans::anchored_grid_reading`). Not a near-interface lever
    // either: the mixed blocks' grid requests read it, bs2's and the
    // point-matched sinusoidal lane's. Its reach is level 1, so no
    // executable carries it (no EXE_FEATURES row) and none requests it.
    bool transmitted_anchors = false;
    // momwire#2407: bs2's C0 basis break at a point feed (`feed_break`). Not
    // a near-interface lever either: bs2's front reads it from the REQUESTED
    // set when it builds the geometry and the basis
    // (`BSplineSeamEngine::build`), as `BSplineSolver` reads its flag at
    // construction. Its reach is level 1, so it has no EXE_FEATURES row: a
    // certification build (MW_EXE_CERTIFY=feed_break) requests it on the two
    // bs2 executables, and the in-process hooks' `features=` do.
    bool feed_break = false;
};
Features &requested_features();
const Features &active_features();
// Asks for the feature `name` (its `momwire._features` name) in every later
// fill, named on line 2 when `stamped` (false for a default-on feature);
// false, and nothing asked, for a name this route does not carry.
bool request_feature(const std::string &name, bool stamped = true);
// Withdraws `name` (a default-on feature the environment turns off, or one
// outside the executable's reach); false for a name this route does not carry.
bool withdraw_feature(const std::string &name);
// Line 2's feature tail for what was requested stamped, as
// `_features.stamp()` spells it: "+name" each, in registry order, or "";
// followed by " uncertified on this platform" once `stamp_uncertified(true)`
// (a certification build running a feature past its reach, momwire#1911).
std::string requested_stamp();
void stamp_uncertified(bool on);
// Back to the start: the default-on features requested unstamped, nothing
// else, and no " uncertified" tail. An executable re-requests what one deck's
// pragma cards add (`DeckPragmas` in standalone/momwire_razor2p.cpp) from
// here, and what its environment asks after that deck.
void reset_requested();

// One buried fill with the requested features on, as the Python solvers'
// scopes put them around theirs; restores what was on before.
class FeatureFill {
  public:
    FeatureFill();
    ~FeatureFill();
    FeatureFill(const FeatureFill &) = delete;
    FeatureFill &operator=(const FeatureFill &) = delete;

  private:
    Features saved_;
    bool saved_taken_;
};

// The requested features with `names` (registry names) added for one run,
// unstamped, and what was requested before put back when it ends -- a test
// hook's `features=` argument: an in-process run of what an executable's
// environment would ask for, for the features no executable carries
// (momwire#1849's point_cplx_staged). A name spelled "-name" is withdrawn
// for the run instead, as an executable's environment set off withdraws a
// default-on feature (momwire#1898's kcl_nullspace, on by default since
// 2026-11-28). A name this route does not carry throws
// std::invalid_argument, and nothing is then left requested.
//
// Threads. The requested set is process-global (it is what an executable's
// environment sets once), and a hook runs its route with the GIL released,
// so two Python threads can be inside two hooks at once. Unguarded, their
// save / restore pairs need not nest: A saves S and asks a, B saves S+a,
// A restores S under B's run, B restores S+a -- `a` left on for the rest of
// the process, which breaks every later flag-off run in it. So every scope,
// an empty `names` included, holds one process-wide lock for its lifetime:
// two scopes never overlap, and a hook's run sees exactly what it asked for.
//
// Construct it with the GIL RELEASED (inside the hook's
// `py::gil_scoped_release`, or around a short one). A scope waiting on the
// lock while holding the GIL would deadlock against a run inside another
// scope that takes the GIL back, as the numpy host's allocations do.
//
// Not covered: a run OUTSIDE any scope (a fill on another thread that
// constructs no FeatureRequest) still reads whatever a live scope asked
// for. The scopes are test hooks' (no production route constructs one);
// tests/test_kcl_nullspace_cxx_1898.py holds the two-thread case.
class FeatureRequest {
  public:
    explicit FeatureRequest(const std::vector<std::string> &names);
    ~FeatureRequest();
    FeatureRequest(const FeatureRequest &) = delete;
    FeatureRequest &operator=(const FeatureRequest &) = delete;

  private:
    std::unique_lock<std::mutex> lock_;  // first: held before saved_ is read
    Features saved_;
};

// A Python fill's own levers around a C++ route it calls inside that fill
// (momwire#2289: the crossing ACA's samples, the direct groups' tables, the
// census): `active_features()` answers `f` on THIS thread for the scope's
// lifetime, then what it answered before. The Python fill holds its levers
// in contextvars, which this route cannot read, so the caller hands them in.
//
// It never writes the process-wide active set: a C++ fill on another thread
// (`FeatureFill`) neither reads these levers nor has its own save / restore
// pair interleaved with this one. Every read on these routes is on the
// calling thread (the column twin and the sheets take the levers as
// arguments), so the thread's own set is the whole of it.
class ActiveFeatures {
  public:
    explicit ActiveFeatures(const Features &f);
    ~ActiveFeatures();
    ActiveFeatures(const ActiveFeatures &) = delete;
    ActiveFeatures &operator=(const ActiveFeatures &) = delete;

  private:
    Features mine_;
    const Features *saved_;
};

// The plane, height and cone sheets built while it lives are dropped when it
// ends; those the process held before stay. An executable lets its sheets
// live until it exits; a Python fill that evaluates through this route
// (momwire#2289) holds one around its call, as its own sheets end with its
// fill (`SheetPlan.sheets`), so a long-lived process does not keep a set per
// frequency. A sheet's nodes depend on its key alone, so one built again
// holds the same values.
class SheetScope {
  public:
    SheetScope();
    ~SheetScope();
    SheetScope(const SheetScope &) = delete;
    SheetScope &operator=(const SheetScope &) = delete;

  private:
    struct Held;
    std::unique_ptr<Held> held_;
};

// Whether the running fill has taken L5's crossing table (`_CrossingFill.taken`).
bool crossing_table_taken();

// The end terms of a crossing block that Python asks for BEFORE the block's
// main tiles, though this route evaluates them after (see the one use, in
// `_razor_crossing_core.cpp`): around them, the table counts as taken only if
// it was before the main tiles (`taken_before`, read then); afterwards it is
// taken if either the main tiles or the end terms took it.
class CrossingEndsFirst {
  public:
    explicit CrossingEndsFirst(bool taken_before);
    ~CrossingEndsFirst();
    CrossingEndsFirst(const CrossingEndsFirst &) = delete;
    CrossingEndsFirst &operator=(const CrossingEndsFirst &) = delete;

  private:
    bool after_main_;
};

// The opt-in feature `crossing_cheb`'s table (`_crossing_cheb_inline.h`): one
// a fill, at one wavenumber, over the fill's extents in rho_eff, height z
// above and depth d below the interface. The column twin it is built from is
// not reentrant, so it is used in three phases and never calls the twin from
// inside a caller's parallel region:
//   1. `mark` (any thread; the table only read): what some rows need -- the
//      boxes they read, and the rows the twin takes (the corner zone, any row
//      outside the extents) -- into the caller's own `Need`;
//   2. `prepare` (one thread, outside any parallel region; the twin threads
//      inside it): the needs built and evaluated, in an order fixed by the
//      needs alone (boxes ascending, twin rows sorted by their bits), so no
//      value depends on the thread count;
//   3. `rows` (any thread; read only): rows a `prepare` covered. A row none
//      covered throws std::logic_error rather than reach the twin.
class CrossingCheb {
  public:
    // Thrown by `prepare` when the fill's rows need more boxes or twin rows
    // than a table holds: the caller declines the table and fills the shipped
    // way (nothing it formed from this table may reach the matrix).
    struct Declined : std::runtime_error {
        using std::runtime_error::runtime_error;
    };
    struct Need {
        std::vector<char> box;      // boxes to build
        std::vector<double> exact;  // (n, 3) rows for the twin, repeats allowed
    };
    CrossingCheb(const Evaluator &ev, double rho_max, double z_max, double d_max);
    ~CrossingCheb();
    CrossingCheb(const CrossingCheb &) = delete;
    CrossingCheb &operator=(const CrossingCheb &) = delete;
    // False when the extents need more boxes than a table indexes: the
    // caller fills the shipped way.
    bool ok() const;
    Need need() const;
    void mark(const double *rows, size_t m, Need &n) const;
    static void merge(Need &into, Need &from);
    void prepare(Need &n);
    void rows(const double *rows, size_t m, Six *out) const;
    // The three phases in one serial call, for a caller whose rows arrive
    // where no parallel region is open (a memo's fresh rows, `Memo::cheb`):
    // the boxes these rows read that no earlier call built, built in one
    // twin call, the twin's rows evaluated, then every row read. A row
    // outside z >= 0 >= z', or not finite, is the twin's. Throws Declined
    // past a limit, and the twin's abort on the evaluator's cancel flag.
    void serve(const double *rows, size_t m, Six *out);
    // What `serve` would build for these n rows (rho_eff, z, z' as three
    // arrays) handed it as one memo's fresh rows -- the boxes they read, in
    // one twin call, and the twin's rows among them -- built, and nothing
    // read (momwire#2320). A box's nodes are a function of the boxes built
    // in the same twin call (`xcheb::Table::build`: one column per rho node,
    // every box on it a member), and a twin row's of the rows evaluated
    // with it; so a restricted fill that hands this every row the square
    // fill's call asks, call for call, then asks its memo only the rows its
    // kept matrix rows read, reads the square fill's values. A memo's hits
    // do not move what is built: a row a memo held was served before, so its
    // box is built and its twin row held.
    void preload(const double *re, const double *z, const double *zp, size_t n);
    // Whether asking these n rows (as `preload` takes them) could build
    // nothing: every finite row in a built box, or among the twin's rows
    // held. A call whose every possible row is settled moves no state of the
    // table, whatever subset of them it asks. Read only (any thread).
    bool settled(const double *re, const double *z, const double *zp, size_t n) const;
    // momwire#2338: whether every row (rho_eff, z, z') with each coordinate
    // inside [lo, hi] (as `preload` takes rows) is settled -- located in a
    // built box. A sufficient condition, never a necessary one: false also
    // when the range reaches the twin's rows (the corner zone, z < 0 < z',
    // past the extents) or more than `budget` candidate boxes, and the
    // caller then asks `settled` of the rows themselves. Read only.
    bool settled_range(const double lo[3], const double hi[3], size_t budget) const;
    // Every built box against the column twin at `per_box` fixed interior
    // points (not nodes): the worst error over the six keys scaled by the
    // point's largest key, where it was, and the points over 1e-8. Serial;
    // a test's check, not part of a fill.
    struct Check {
        int64_t points = 0, over_1e8 = 0;
        double worst = 0.0;
        double at[3] = {0.0, 0.0, 0.0};
    };
    Check check(int per_box);
    // After a fill's last row: the self-check a test asked for
    // (`crossing_cheb_set_check`), into the counts. Serial.
    void finish();

  private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// What the tables did since the last reset, summed as each one ends: the
// fills that built one and those that declined it (`ok` false), boxes built,
// nodes evaluated, and rows read from boxes and from the twin's rows.
// With a self-check asked for, the points checked, those over 1e-8 and the
// worst (`CrossingCheb::Check`) over every fill.
// `small`: the fills under the size scope (`crossing_cheb_in_scope`), which
// built none and took the shipped route.
struct CrossingChebCounts {
    int64_t fills = 0, declined = 0, boxes = 0, nodes = 0, table_rows = 0, exact_rows = 0, small = 0;
    // Table rows whose depth sums a thread held (`xcheb::DepthCache`), and
    // those that formed them; both 0 with the cache off.
    int64_t depth_hits = 0, depth_misses = 0;
    int64_t check_points = 0, check_over_1e8 = 0;
    double check_worst = 0.0;
};
CrossingChebCounts crossing_cheb_counts(bool reset);
void crossing_cheb_declined();
// A test's hook: every later fill's table checked at `per_box` points a box
// as it finishes (0: none, the default). Returns the previous setting.
int crossing_cheb_set_check(int per_box);
// A test's hook: false makes every later `CrossingCheb::preload` build
// nothing, so a restricted fill's table builds what its own asks need, in
// its own calls (the replay a restricted fill's bits rest on, off).
// Returns the previous setting.
bool crossing_cheb_set_preload(bool on);
// The same hook's state: razor2p's restricted serve (momwire#2323) replays the
// square fill's marks only while it is on.
bool crossing_cheb_preload_on();
// A test's hook: false makes every later table row contract its box whole
// (`xcheb::contract`), not from a thread's held depth sums -- the reference
// the cache's bits are held to. Returns the previous setting.
bool crossing_cheb_set_depth_cache(bool on);
// A test's hook: the boxes a table may build before its fill declines it
// (`xcheb::MAX_BUILT`; 0 restores it). Returns the previous setting.
size_t crossing_cheb_set_max_built(size_t boxes);

// `crossing_cheb`'s size scope (on by default since 2026-12-09, Steve,
// momwire#1173): a crossing fill builds a table only when its crossing is
// large enough to repay one. The measure is a count of the deck's own near
// quadrature (`near_axis_size` in `_crossing_shared_inline.h`, bs2's
// `axis_data` knobs, used by both crossing fills): per crossing axis, the
// nodes on its segments and those on its segments with an end on the plane.
// A fill takes the table when EITHER
//   * all node pairs, above x below, reach CROSSING_CHEB_MIN_NODE_PAIRS, or
//   * the plane node pairs, above x below, reach CROSSING_CHEB_MIN_PLANE_PAIRS
//     (the graded panels at a crossing: the pairs the shipped route pays
//     most for, and the table least).
// Under both the fill is the shipped route, bit for bit, whatever asked for
// the feature. Known before any table work, from the segments alone, so
// neither the thread count nor the platform moves it, and read by the one
// C++ route the executables and the Python solvers share.
//
// The measurement (Haswell i7-4770K, the nec5-bs2 and nec5-razor2p avx2
// executables from 502d85f8, 4 threads, a fresh Sommerfeld store per run,
// wall time with the table forced off against forced on; medians of 5 near
// the bounds, single runs elsewhere): every deck either route takes the table
// on under tests/fixtures and tests/data, the radial-field benches, and
// seven invented decks placed near the bounds (hub3/4/6, dan5/6/8,
// rod2r_field). Taken:
//   - plane pairs >= 4,320: hub3 4.4x / 5.4x (bs2 / razor2p), hub4 2.8x /
//     3.4x, hub6 5.8x / 6.6x, hub8 7.5x, rf8_crossing 2.5x / 4.1x;
//     d4_slant (4,608) 0.99x / 1.00x, inside its run-to-run spread.
//   - node pairs over the bound (none measured between 100,192 and 160,000
//     without the plane pairs too): shallow_s200 1.26x / 1.12x, radial8_pair_reuse
//     2.7x, aca_vertical_screen 1.07x, radial_field_n8 2.2x, rf16 8.5x.
// Left on the shipped route: every deck under 45,000 node pairs with few
// plane pairs lost 20-60 ms to the table (0.58x-0.98x: rod2r, the hub1
// family, the Dan family, b01/b02, buried_near_field, d3_hub); between
// 47,000 and 101,000 node pairs (fat_hub, fat_slant, dan5/6/8, stub radials,
// wa7ark, rod2r_field) the table moved the time by -30 to +90 ms, and in
// opposite directions on the two fills (dan6: bs2 0.88x, razor2p 1.20x;
// fat_slant 1.06x, 0.79x), which no count of the geometry tried separates.
constexpr int64_t CROSSING_CHEB_MIN_NODE_PAIRS = 131072;
constexpr int64_t CROSSING_CHEB_MIN_PLANE_PAIRS = 4096;
// One crossing axis's count (`near_axis_size`).
struct ChebAxisSize {
    int64_t nodes = 0, plane = 0;
};
// A crossing's size: the above axis's count times the below axis's.
struct ChebSize {
    int64_t node_pairs = 0, plane_pairs = 0;
    ChebSize(const ChebAxisSize &above, const ChebAxisSize &below)
        : node_pairs(above.nodes * below.nodes), plane_pairs(above.plane * below.plane) {}
};
// Whether a fill of this size takes the table: the scope above, or the
// test hook's bound in place of both. One that does not is counted
// (`small`).
bool crossing_cheb_in_scope(const ChebSize &size);
// The same verdict, counted nowhere: for a caller that asks before any fill
// (momwire#2316: the sector routes decline a deck whose square fill the
// table serves).
bool crossing_cheb_scope_holds(const ChebSize &size);
// A test's hook: one bound, in place of both of the scope's, for every
// later fill (0 restores the scope). Returns the previous setting.
int64_t crossing_cheb_set_min_node_pairs(int64_t pairs);

// Python's repr of a float (the refusals' numbers), `_py_text.h`'s.
using ::mw::pytext::py_repr;

}  // namespace ni_eval
