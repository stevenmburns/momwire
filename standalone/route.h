// The C++ route's entry points, in std types only. route.cpp is compiled
// TWICE: as `mw::exe` with OpenMP (the threaded fill), and as `mws::exe` with
// `-Dmw=mws` and no OpenMP at all, so a one-thread answer never enters the
// OpenMP runtime (its first use costs 2-8 ms on Windows). Both copies are the
// same source with the same arithmetic; the corpus gate holds each to the
// launcher's bytes (1 thread: the serial copy; more: the threaded one).
//
// No include guard on purpose: momwire_razor2p.cpp includes it once per
// namespace (the second time with `mw` defined as `mws`).
#include <string>
#include <vector>

namespace mw {
namespace exe {

// The largest solve (basis functions) the deck's served runs prepare, or -1
// when the structure half does not serve it (the deck then goes elsewhere).
// `open_end`: the text is a stream's piece (momwire#1512). `crossing_pairs`,
// when given: the largest buried crossing block a run fills, its above
// segments times its below segments (0 for a deck with none), the size
// policy's second measure (`threads_for`). `below_pairs`, when given: the
// largest wholly-buried (below-plane) run's segment pairs, its segments
// squared (0 for a deck with none), the third.
long long largest_solve(const std::string &latin1_text, bool open_end = false,
                        long long *crossing_pairs = nullptr, long long *below_pairs = nullptr);

#if MW_EXE_BSPLINE
// The B-spline degree this copy answers with from now on, as its basis name
// ("bs1", "bs2", "bs3"; momwire#1782). "bs2" until called. A name that is
// none of the three leaves it as it was and returns false.
bool configure_basis(const std::string &basis);
#endif

// The Sommerfeld grid's persistent store for this copy (serial or threaded):
// `tag` is the executable's identity, its version and build
// (`somm_core::configure_disk_cache`).
void configure_grid_cache(const std::string &tag);

// `momwire-nec5-razor2p`'s printout for this deck, on the executable's own
// OpenBLAS (the `sys._mw_host_lapack` route). True: `printout` holds the
// file's bytes. False: declined, `reason` says why. With `arrays_dir`, each
// finished run's arrays are written there (the gate's).
// `failed`: declined because a C++ exception escaped (`failure_kind` is
// "MemoryError" for std::bad_alloc, else "RuntimeError"; `failure_message`
// its what()), which the no-Python build reports as an INTERNAL ERROR.
// `open_end`: the text is a stream's piece (momwire#1512, `razor_printout`);
// `served`: every structure solved and printed (no refusal, nothing raised),
// so a stream goes on after it.
// The experimental features (`momwire._features` names) the executable
// accepted from its environment, for this copy's answers from now on: each
// asked of the buried fills (`ni_eval::request_feature`) and named on line 2
// of every printout unless `stamped` is false (a default-on feature, which
// line 2 does not name). False when this copy carries a name not (nothing of
// that name is asked).
bool configure_features(const std::vector<std::string> &names, bool stamped = true);
// The default-on features (requested from the start, `ni_eval`) that this
// executable runs off: set off in its environment, or outside its reach.
bool withdraw_features(const std::vector<std::string> &names);
// Line 2 says " uncertified on this platform" after the features it names
// (a certification build running a feature past its reach, as Python's
// `_features.stamp` says it there; momwire#1911).
void stamp_uncertified(bool on);
// Line 2 ends in the deck's ignored-pragma note, then a deprecated executable
// name's "(renamed from ...)" (momwire#2090), after the features; "" adds
// nothing. Apart from the features because an overflowing line 2 cuts them
// first (momwire#2158).
void stamp_notes(const std::string &pragma, const std::string &rename);
// Every feature request, stamp tail and note back to the start (the
// default-on features only), so a deck's pragma cards are requested from
// scratch and withdrawn after it (`DeckPragmas` in momwire_razor2p.cpp).
void reset_features();
// razor2p's fill-pair reuse plans (momwire#1971, `razor::reuse::cache_counters`;
// on the sinusoidal route its own, `sinusoidal::pair_reuse::counters`)
// this copy has built, how many of those built came back declined, and how
// many it found, process totals: the MW_EXE_TIMES gate line's, so a test can
// tell the reuse ran (built - declined >= 1: a declined plan fills as off;
// on nec5-bs2's and nec42-bs2's routes bs2's census,
// `bspline::reuse::cache_counters`).
void reuse_plans(long long &built, long long &declined, long long &found);
// The sinusoidal route's last fill under `pair_reuse` (momwire#1911):
// "served", the reason it declined, or "" (not asked, or another route's).
std::string reuse_outcome();
// The port solves this copy took with `kcl_nullspace` on (momwire#1898,
// `bspline::kcl_nullspace_counts`), process totals: `reduced` and the ones
// that fell back to the Schur route (`schur`, every "schur: <reason>"). The
// MW_EXE_TIMES gate line's, so a test can tell the reduction ran on the bs2
// routes; 0 and 0 on the others, which solve no junction rows.
void kcl_routes(long long &reduced, long long &schur);
// The buried fill's crossing main sandwiches this copy keyed under
// `pair_reuse` and those that declined the key (momwire#2237 step 6,
// `bspline::cross_triple_routes`), process totals: the MW_EXE_TIMES gate
// line's, so a test can tell the keyed cross family ran on the bs2 routes;
// 0 and 0 on the others, which have no bs2 crossing serve.
void cross_keyed(long long &keyed, long long &declined);
// The crossing tables under `crossing_cheb` (`ni_eval::crossing_cheb_counts`;
// razor2p's and bs2's routes),
// process totals: the fills that built one, those that declined it, and the
// rows read from the table and from the column twin, and the fills under its
// size scope (`small`, `ni_eval::crossing_cheb_in_scope`). The MW_EXE_TIMES
// gate line's, so a test can tell the table route ran; zeros on the routes
// without one.
void crossing_cheb_rows(long long &fills, long long &declined, long long &table_rows, long long &twin_rows,
                        long long &small);
// bs2's `bend_exact_kernel` plans (`bend_bs2::plan_for`, momwire#2494):
// built, and found in the store, process totals; zeros off bs2. The
// MW_EXE_TIMES gate line's, so a test can tell an FR sweep built one.
void bend_plans(long long &built, long long &found);

// razor2p's bent-pair corrections under `bend_exact_kernel` (momwire#2494,
// `razor::bend_counts`), process totals: fills corrected, pairs corrected
// and unique pair moments evaluated. The MW_EXE_TIMES gate line's, so a test
// can tell the correction ran and count its pairs against Python's plan.
void razor_bend_pairs(long long &corrections, long long &pairs, long long &evaluated);

// The advisories the last `answer` or `nec2_render` of this copy raised, and
// forgets them (`point_gap::take`, momwire#2539): each the launcher's stderr
// line, newline included, in order. A declined deck's are the caller's to
// drop.
std::vector<std::string> take_advisories();

// The NEC-2 portal (momwire#2065; route_sin.cpp, MW_ROUTE_NEC2 only): one
// deck body's frame as `render_deck(body)` writes it (`_nec2_printout_core.h`),
// UTF-8 lines with no banner and no NX echo, and its stderr lines. False:
// declined, `reason` says why; `failed` as for `answer`. `end_cap`: the
// `nec2_end_cap` mode (0 off, 1 asked for, 2 the launcher's default).
bool nec2_render(const std::string &latin1_body, int end_cap, std::vector<std::string> &out,
                 std::vector<std::string> &err, std::string &reason, bool *failed = nullptr,
                 std::string *failure_kind = nullptr, std::string *failure_message = nullptr);
// The largest solve (segments) one deck body asks for, or -1.
long long nec2_largest_solve(const std::string &latin1_body);

bool answer(const std::string &latin1_text, const std::string &version, const std::string &variant,
            const std::string &arrays_dir, std::string &printout, std::string &reason,
            bool *failed = nullptr, std::string *failure_kind = nullptr,
            std::string *failure_message = nullptr, std::string *raised_kind = nullptr,
            bool open_end = false, bool *served = nullptr);

}  // namespace exe
}  // namespace mw
