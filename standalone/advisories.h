// What an executable writes of its advisories on stderr (momwire#2539), as
// the launchers do. The routes hand over each answer's lines (route.h's
// `take_advisories`, today the point-gap one alone); this decides which are
// shown, and is the C++ copy of `momwire_serve_client`'s `advisories_mode`,
// `AdvisoryBudget` and `CappedStderr` (momwire#2119): nothing unless
// MOMWIRE_ADVISORIES asks, then each deck's under a line naming it, a deck's
// repeats once (`deck`) or each time (`all`), at most CAP bytes a process.
//
// The NEC-2 portal's bare stdin form is the one that does not go through
// that shell: its warnings are the interpreter's own display, always on and
// once per text a process (`direct`).
#pragma once

#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

namespace mw {
namespace advisories {

// `ADVISORIES_CAP`, `ADVISORIES_LABEL_ROOM`, `ADVISORIES_DIVIDER_HEAD`,
// `ADVISORIES_CAPPED`
constexpr std::size_t CAP = 3072;
constexpr std::size_t LABEL_ROOM = 200;
constexpr const char *DIVIDER_HEAD = "momwire: advisories for ";
constexpr const char *CAPPED =
    "momwire: further advisories not shown (one process writes at most 3072 bytes of them); "
    "MOMWIRE_ADVISORIES=off turns them off\n";

enum class Mode { off, deck, all, direct };

// `advisories_mode()`
inline Mode mode_asked() {
    const char *raw = std::getenv("MOMWIRE_ADVISORIES");
    std::string v = raw == nullptr ? "" : raw;
    const char *const blank = " \t\n\r\f\v";
    const std::size_t b = v.find_first_not_of(blank);
    v = b == std::string::npos ? std::string() : v.substr(b, v.find_last_not_of(blank) - b + 1);
    for (char &c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (const char *word : {"deck", "stderr", "on", "1", "yes", "true"})
        if (v == word) return Mode::deck;
    return v == "all" ? Mode::all : Mode::off;
}

// One character as stderr shows it, and its `advisory_cost`: the length of
// its ASCII or backslash-escaped spelling, one more for a newline.
struct Shown {
    std::string bytes;
    std::size_t cost;
};

// `text` (the OS's bytes) as the characters Python reads them as: UTF-8, any
// other byte a surrogate escape, which stderr's `backslashreplace` spells
// `\udcXX`. (On Windows such a byte is the console code page's: as it is.)
inline std::vector<Shown> characters(const std::string &text) {
    std::vector<Shown> out;
    for (std::size_t i = 0; i < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        std::size_t n = c < 0x80 ? 1 : c >= 0xC2 && c < 0xE0 ? 2 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0;
        bool ok = n > 0 && i + n <= text.size();
        for (std::size_t k = 1; ok && k < n; k++) ok = (static_cast<unsigned char>(text[i + k]) & 0xC0) == 0x80;
        if (ok && n > 2) {  // overlong, a surrogate, or past U+10FFFF
            const unsigned char d = static_cast<unsigned char>(text[i + 1]);
            ok = !(c == 0xE0 && d < 0xA0) && !(c == 0xED && d >= 0xA0) && !(c == 0xF0 && d < 0x90) &&
                 !(c == 0xF4 && d >= 0x90);
        }
        if (!ok) {
#if defined(_WIN32)
            out.push_back({std::string(1, text[i]), 4});
#else
            char esc[8];
            std::snprintf(esc, sizeof esc, "\\udc%02x", static_cast<unsigned>(c));
            out.push_back({esc, 6});
#endif
            i++;
            continue;
        }
        const std::size_t cost = n == 1 ? (c == '\n' ? 2u : 1u) : n == 2 ? (c < 0xC4 ? 4u : 6u) : n == 3 ? 6u : 10u;
        out.push_back({text.substr(i, n), cost});
        i += n;
    }
    return out;
}

inline std::size_t cost(const std::string &text) {
    std::size_t total = 0;
    for (const Shown &s : characters(text)) total += s.cost;
    return total;
}

// `advisories_divider(label)`
inline std::string divider(const std::string &label) {
    const std::vector<Shown> chars = characters(label);
    std::size_t total = 0, from = 0;
    for (const Shown &s : chars) total += s.cost;
    std::string out = DIVIDER_HEAD;
    if (total > LABEL_ROOM) {
        while (from < chars.size() && total > LABEL_ROOM - 3) total -= chars[from++].cost;
        out += "...";
    }
    for (std::size_t k = from; k < chars.size(); k++) out += chars[k].bytes;
    return out + "\n";
}

class Stderr {
  public:
    void set_mode(Mode mode) { mode_ = mode; }
    // `CappedStderr.begin_deck(label)`: `label` a deck's path or `structure`'s
    void begin_deck(const std::string &label) {
        divider_ = mode_ == Mode::off ? std::string() : divider(label);
        seen_.clear();
    }
    // `stream_label(number)`, of the stream's next structure
    void begin_structure() { begin_deck("structure " + std::to_string(++structures_) + " of the stream"); }
    // One answer's lines, in order; an empty one is where the once-only
    // memory of the `direct` mode is forgotten (`point_gap::forget`).
    void show(const std::vector<std::string> &lines) {
        if (mode_ == Mode::off) return;
        for (const std::string &line : lines) {
            if (line.empty()) {
                if (mode_ == Mode::direct) seen_.clear();
            } else if (mode_ == Mode::direct) {
                if (seen_.insert(line).second) write(line);
            } else if (mode_ == Mode::all || seen_.count(line) == 0) {
                capped(line);
            }
        }
    }

  private:
    static void write(const std::string &text) {
        std::fwrite(text.data(), 1, text.size(), stderr);
        std::fflush(stderr);
    }
    // `CappedStderr.write` through `AdvisoryBudget.take`
    void capped(const std::string &line) {
        if (full_) return;
        const std::string piece = divider_ + line;
        const std::size_t c = cost(piece);
        if (used_ + c > CAP) {
            full_ = true;
            write(CAPPED);
            return;
        }
        used_ += c;
        write(piece);
        divider_.clear();
        if (mode_ == Mode::deck) seen_.insert(line);
    }

    Mode mode_ = Mode::off;
    std::string divider_;
    std::set<std::string> seen_;
    std::size_t used_ = 0;
    long long structures_ = 0;
    bool full_ = false;
};

}  // namespace advisories
}  // namespace mw
