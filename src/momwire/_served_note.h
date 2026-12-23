// The printout's served notes, as the no-Python executables print them
// (`momwire._served`, momwire#2186): under line 2, one note per feature line
// 2 names, saying whether it served the solves since the last header.
//
// The executables carry one of the two noted features, `pair_reuse`, so this
// is that one's half of `_served`: the same note text and the same placement,
// byte for byte, which the exe-vs-launcher gates hold
// (tests/test_standalone_nopython.py, tests/test_standalone_nec42.py).
//
// Each route records one outcome per SOLVE where the solve decides (bs2's
// `bspline_solve_front`, razor2p's `RazorPrintoutEngine::solve`, the
// point-matched fill's `assemble_Z`), from the reason Python's solver keeps
// in `pair_reuse_declined`; a header consumes them. Nothing is recorded
// unless an executable's answer is running (`Armed`), so the cores the
// Python extension compiles from the same sources record nothing.
//
// Header-only: route.cpp's two copies (`mw`, and `mws` by `-Dmw=mws`) each
// get their own ledger, read by the header writer of the same copy.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace mw {
namespace served {

// `_served.WIDTH`, `_served.PREFIX`, `_served.NO_REASON`,
// `_fill_report.NO_PLAN_READ`
constexpr std::size_t WIDTH = 132;
constexpr const char *PREFIX = " momwire: ";
constexpr const char *NO_REASON = "no reason given";
constexpr const char *NO_PLAN_READ = "this fill's route reads no reuse plan";
// `_served.CROSS_KEYED`: bs2's buried fill keyed its cross family
// (momwire#2237 step 6), "pair_reuse used (buried cross family keyed)"
constexpr const char *CROSS_KEYED = "buried cross family keyed";

struct Outcome {
    bool used;
    std::string reason;  // why not, when not used
    std::string detail;  // what it served, when used ("" for nothing to say)
};

struct Ledger {
    int armed = 0;
    std::vector<Outcome> pair_reuse;
    // `_served.acted("feed_break")` (momwire#2407): whether a solve since the
    // last header broke the basis. Recorded armed or not, since the in-process
    // hook's line 2 reads it as the executables' does; a header consumes it.
    bool feed_break_acted = false;
};

inline Ledger &ledger() {
    static Ledger l;
    return l;
}

// An executable's answer: solves record from here to the end of scope.
struct Armed {
    Armed() {
        if (ledger().armed++ == 0) {
            ledger().pair_reuse.clear();
            ledger().feed_break_acted = false;
        }
    }
    ~Armed() {
        if (--ledger().armed == 0) {
            ledger().pair_reuse.clear();
            ledger().feed_break_acted = false;
        }
    }
    Armed(const Armed &) = delete;
    Armed &operator=(const Armed &) = delete;
};

// razor2p's refusal tokens in the advisory's words (`_fill_report._RAZOR_REASONS`),
// and every reason on one line (`_served._reason`).
inline std::string reason_words(const std::string &raw) {
    static const char *const TOKENS[][2] = {
        {"no-kernel", "the C++ reuse kernel is not built here"},
        {"restricted", "only part of the matrix was filled, which reuse does not cover"},
        {"path-rule", "the deck's integration path rule is not the one reuse serves"},
        {"chop", "the fill's moments are chopped, which reuse does not serve"},
        {"complex-k", "a complex wavenumber (a fill inside a lossy medium)"},
        {"numpy-route", "this fill takes the numpy route, not the fused kernel"},
        {"image-token", "the ground image's moments do not match the direct block's"},
        {"unfused", "this fill does not take the fused kernel"},
    };
    std::string text = raw;
    for (const auto &t : TOKENS)
        if (raw == t[0]) text = t[1];
    std::string out;
    bool gap = false;
    for (char c : text) {
        const bool space = c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
        if (space) {
            gap = !out.empty();
            continue;
        }
        if (gap) out += ' ';
        gap = false;
        out += c;
    }
    return out.empty() ? std::string(NO_REASON) : out;
}

// One solve's `pair_reuse` outcome: `why` is the declined reason (raw), ""
// when the solve took the plan; `detail` what a used one served, "" for
// nothing to say (`_served.Outcome.detail`).
inline void pair_reuse(bool used, const std::string &why, const std::string &detail = std::string()) {
    Ledger &l = ledger();
    if (l.armed == 0) return;
    l.pair_reuse.push_back({used, used ? std::string() : reason_words(why), used ? detail : std::string()});
}

// One solve's `feed_break` outcome (`_served.record_feature`): whether its
// break acted, the guard and the ports deciding (momwire#2407).
inline void feed_break(bool acted) {
    if (acted) ledger().feed_break_acted = true;
}

// `_served.note`: the first used solve's detail, if any, in brackets.
inline std::string note(const std::string &name, const std::vector<Outcome> &solves) {
    const std::size_t n = solves.size();
    std::size_t k = 0;
    std::string reason, detail;
    for (const Outcome &s : solves) {
        if (s.used) {
            k++;
            if (detail.empty() && !s.detail.empty()) detail = s.detail;
        } else if (reason.empty() && !s.reason.empty()) {
            reason = s.reason;
        }
    }
    if (reason.empty()) reason = NO_REASON;
    const std::string tail = detail.empty() ? std::string() : " (" + detail + ")";
    std::string text;
    if (k == n)
        text = name + " used" + (n == 1 ? std::string() : " at all " + std::to_string(n) + " solves") + tail;
    else if (k == 0)
        text = name + " not used" + (n == 1 ? std::string() : " at any of " + std::to_string(n) + " solves") +
               " - " + reason;
    else
        text = name + " used at " + std::to_string(k) + " of " + std::to_string(n) + " solves" + tail +
               "; not used at the rest - " + reason;
    std::string line = PREFIX + text;
    if (line.size() > WIDTH) line = line.substr(0, WIDTH - 3) + "...";
    return line;
}

// Whether line 2's feature tail `marker` names `name` (`+name`, then `+`, a
// blank or the end).
inline bool names_feature(const std::string &marker, const std::string &name) {
    const std::string token = "+" + name;
    for (std::size_t at = marker.find(token); at != std::string::npos; at = marker.find(token, at + 1)) {
        const std::size_t end = at + token.size();
        if (end == marker.size() || marker[end] == '+' || marker[end] == ' ') return true;
    }
    return false;
}

// Line 2's feature tail `marker` as it is shown (`_features.stamped`'s
// `stamp_acted` rule): `+feed_break` only when a solve since the last header
// broke the basis; a declined, run-only or NEC-5-seam break is the off answer
// bit for bit. When it was the tail's only feature, the tail's "uncertified"
// note goes with it (feed_break is certified wherever an executable runs it,
// so it is never the note's cause). Read before `place` consumes the record.
inline std::string line2_marker(const std::string &marker) {
    const std::string token = "+feed_break";
    if (ledger().feed_break_acted) return marker;
    std::string out = marker;
    for (std::size_t at = out.find(token); at != std::string::npos; at = out.find(token, at)) {
        const std::size_t end = at + token.size();
        if (end != out.size() && out[end] != '+' && out[end] != ' ') {
            at = end;
            continue;
        }
        out.erase(at, token.size());
    }
    // a tail left with no feature: its note, and the blank before it, go
    const std::string note = " uncertified on this platform";
    const std::size_t n = out.find(note);
    if (n != std::string::npos && (n == 0 || out[n - 1] == ' ')) out.erase(n, note.size());
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

// `_served.place(lines, at, notes(...))`: the notes for the features `marker`
// names, over the blank lines from index `at` on; the solves recorded so far
// are consumed. A note with no blank line left for it is dropped.
inline void place(std::vector<std::string> &lines, std::size_t at, const std::string &marker) {
    Ledger &l = ledger();
    std::vector<std::string> notes;
    if (names_feature(marker, "pair_reuse") && !l.pair_reuse.empty()) notes.push_back(note("pair_reuse", l.pair_reuse));
    l.pair_reuse.clear();
    l.feed_break_acted = false;
    for (std::size_t i = 0; i < notes.size(); i++) {
        const std::size_t j = at + i;
        if (j >= lines.size() || !lines[j].empty()) break;
        lines[j] = notes[i];
    }
}

}  // namespace served
}  // namespace mw
