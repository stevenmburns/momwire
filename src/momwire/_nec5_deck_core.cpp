// The NEC-5 deck reader -- see `_nec5_deck_core.h`. Each function below
// names the Python it is a copy of; the messages are that Python's, byte for
// byte, and the ORDER in which fields are read is too, because an integer
// field is converted when it is read and an infinite or NaN one raises there.
#include "_nec5_deck_core.h"

#include <algorithm>
#include <cerrno>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>

#if defined(_MSC_VER)
// The extension's MSVC flags are /fp:fast, which licenses the compiler to
// assume no NaN; the reader compares NaN fields as Python does.
#pragma float_control(precise, on, push)
#include <locale.h>
#else
#include <locale.h>
#if defined(__APPLE__)
#include <xlocale.h>
#endif
#endif

namespace mw {
namespace nec5 {

// ============================================================================
// Int
// ============================================================================

static const std::uint32_t kBase = 1000000000u;

void Int::set_i64(long long v) {
    mag_.clear();
    neg_ = v < 0;
    // magnitude without overflowing on LLONG_MIN
    unsigned long long m = neg_ ? 0ull - static_cast<unsigned long long>(v)
                                : static_cast<unsigned long long>(v);
    while (m) {
        mag_.push_back(static_cast<std::uint32_t>(m % kBase));
        m /= kBase;
    }
    if (mag_.empty()) neg_ = false;
}

void Int::trim() {
    while (!mag_.empty() && mag_.back() == 0) mag_.pop_back();
    if (mag_.empty()) neg_ = false;
}

Int Int::from_integral_double(double d) {
    if (d > -9.2e18 && d < 9.2e18) return Int(static_cast<long long>(d));
    // |d| >= 2^63: an integer mantissa times a power of two, doubled exactly.
    int e = 0;
    double m = std::frexp(std::fabs(d), &e);  // |d| = m * 2^e, m in [0.5, 1)
    Int out(static_cast<long long>(std::ldexp(m, 53)));
    for (int k = 0; k < e - 53; ++k) out = out + out;
    if (d < 0) out = Int(0) - out;
    return out;
}

bool Int::fits_i64() const {
    static const Int lo(std::numeric_limits<long long>::min());
    static const Int hi(std::numeric_limits<long long>::max());
    return *this >= lo && *this <= hi;
}

long long Int::i64() const {
    if (!fits_i64()) throw std::out_of_range("Int does not fit in 64 bits: " + str());
    unsigned long long m = 0;
    for (std::size_t k = mag_.size(); k-- > 0;) m = m * kBase + mag_[k];
    return neg_ ? static_cast<long long>(0ull - m) : static_cast<long long>(m);
}

std::string Int::str() const {
    if (mag_.empty()) return "0";
    std::string s = neg_ ? "-" : "";
    s += std::to_string(mag_.back());
    char buf[16];
    for (std::size_t k = mag_.size() - 1; k-- > 0;) {
        std::snprintf(buf, sizeof buf, "%09u", static_cast<unsigned>(mag_[k]));
        s += buf;
    }
    return s;
}

Int Int::abs() const {
    Int out = *this;
    out.neg_ = false;
    return out;
}

static int cmp_mag(const std::vector<std::uint32_t> &a, const std::vector<std::uint32_t> &b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (std::size_t k = a.size(); k-- > 0;)
        if (a[k] != b[k]) return a[k] < b[k] ? -1 : 1;
    return 0;
}

static std::vector<std::uint32_t> add_mag(const std::vector<std::uint32_t> &a,
                                          const std::vector<std::uint32_t> &b) {
    std::vector<std::uint32_t> out;
    std::uint32_t carry = 0;
    for (std::size_t k = 0; k < std::max(a.size(), b.size()) || carry; ++k) {
        std::uint64_t s = carry;
        if (k < a.size()) s += a[k];
        if (k < b.size()) s += b[k];
        out.push_back(static_cast<std::uint32_t>(s % kBase));
        carry = static_cast<std::uint32_t>(s / kBase);
    }
    return out;
}

// |a| >= |b| required
static std::vector<std::uint32_t> sub_mag(const std::vector<std::uint32_t> &a,
                                          const std::vector<std::uint32_t> &b) {
    std::vector<std::uint32_t> out(a);
    std::int64_t borrow = 0;
    for (std::size_t k = 0; k < out.size(); ++k) {
        std::int64_t d = static_cast<std::int64_t>(out[k]) - borrow - (k < b.size() ? b[k] : 0);
        borrow = d < 0;
        if (d < 0) d += kBase;
        out[k] = static_cast<std::uint32_t>(d);
    }
    return out;
}

int Int::compare(const Int &o) const {
    if (neg_ != o.neg_) return neg_ ? -1 : 1;
    int c = cmp_mag(mag_, o.mag_);
    return neg_ ? -c : c;
}

Int Int::operator+(const Int &o) const {
    Int out;
    if (neg_ == o.neg_) {
        out.mag_ = add_mag(mag_, o.mag_);
        out.neg_ = neg_;
    } else if (cmp_mag(mag_, o.mag_) >= 0) {
        out.mag_ = sub_mag(mag_, o.mag_);
        out.neg_ = neg_;
    } else {
        out.mag_ = sub_mag(o.mag_, mag_);
        out.neg_ = o.neg_;
    }
    out.trim();
    return out;
}

Int Int::operator-(const Int &o) const {
    Int neg = o;
    if (!neg.mag_.empty()) neg.neg_ = !neg.neg_;
    return *this + neg;
}

const char *error_kind_name(ErrorKind k) {
    switch (k) {
    case ErrorKind::deck_error: return "DeckError";
    case ErrorKind::overflow_error: return "OverflowError";
    case ErrorKind::value_error: return "ValueError";
    case ErrorKind::index_error: return "IndexError";
    case ErrorKind::serve_refusal: return "ServeRefusal";
    }
    return "?";
}

// ============================================================================
// Python's str rules over latin-1 (one byte = one code point)
// ============================================================================

namespace {

typedef unsigned char uc;

bool py_isspace(uc c) {
    return (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x20) || c == 0x85 || c == 0xa0;
}

bool py_isalpha(uc c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == 0xaa || c == 0xb5 ||
           c == 0xba || (c >= 0xc0 && c <= 0xd6) || (c >= 0xd8 && c <= 0xf6) || c >= 0xf8;
}

bool py_isdigit(uc c) { return (c >= '0' && c <= '9') || c == 0xb2 || c == 0xb3 || c == 0xb9; }

// str.splitlines' boundaries (\r\n is one)
bool py_linebreak(uc c) {
    return c == '\n' || c == '\r' || c == 0x0b || c == 0x0c || c == 0x1c || c == 0x1d ||
           c == 0x1e || c == 0x85;
}

void put_utf8(std::string &out, std::uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xc0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3f));
    } else {
        out += static_cast<char>(0xe0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
        out += static_cast<char>(0x80 | (cp & 0x3f));
    }
}

std::string utf8(const std::string &latin1) {
    std::string out;
    out.reserve(latin1.size());
    for (char ch : latin1) put_utf8(out, static_cast<uc>(ch));
    return out;
}

// str.upper(), as UTF-8 (it leaves latin-1: µ -> U+039C, ÿ -> U+0178,
// ß -> "SS"), and the length Python sees.
std::string py_upper(const std::string &latin1, std::size_t *length = nullptr) {
    std::string out;
    std::size_t n = 0;
    for (char ch : latin1) {
        uc c = static_cast<uc>(ch);
        if (c >= 'a' && c <= 'z') {
            put_utf8(out, c - 0x20);
        } else if (c == 0xb5) {
            put_utf8(out, 0x039c);
        } else if (c == 0xdf) {
            out += "SS";
            ++n;
        } else if (c == 0xff) {
            put_utf8(out, 0x0178);
        } else if (c >= 0xe0 && c <= 0xfe && c != 0xf7) {
            put_utf8(out, c - 0x20);
        } else {
            put_utf8(out, c);
        }
        ++n;
    }
    if (length) *length = n;
    return out;
}

// The first `n` code points (Python's `s[:n]`).
std::string head(const std::string &s, std::size_t n) { return s.substr(0, std::min(n, s.size())); }

std::string py_strip(const std::string &s) {
    std::size_t a = 0, b = s.size();
    while (a < b && py_isspace(static_cast<uc>(s[a]))) ++a;
    while (b > a && py_isspace(static_cast<uc>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::vector<std::string> py_split(const std::string &s) {
    std::vector<std::string> out;
    std::size_t k = 0;
    while (k < s.size()) {
        while (k < s.size() && py_isspace(static_cast<uc>(s[k]))) ++k;
        if (k >= s.size()) break;
        std::size_t start = k;
        while (k < s.size() && !py_isspace(static_cast<uc>(s[k]))) ++k;
        out.push_back(s.substr(start, k - start));
    }
    return out;
}

std::vector<std::string> py_splitlines(const std::string &s) {
    std::vector<std::string> out;
    std::size_t k = 0, start = 0;
    while (k < s.size()) {
        uc c = static_cast<uc>(s[k]);
        if (py_linebreak(c)) {
            out.push_back(s.substr(start, k - start));
            if (c == '\r' && k + 1 < s.size() && s[k + 1] == '\n') ++k;
            start = ++k;
        } else {
            ++k;
        }
    }
    if (start < s.size()) out.push_back(s.substr(start));
    return out;
}

std::string replace_char(std::string s, char from, char to) {
    std::replace(s.begin(), s.end(), from, to);
    return s;
}

// --- numbers -----------------------------------------------------------------

double strtod_c(const char *s) {
#if defined(_MSC_VER)
    static _locale_t c = _create_locale(LC_NUMERIC, "C");
    return _strtod_l(s, nullptr, c);
#elif defined(__MINGW32__)
    // MinGW-w64 (the static Windows executables, windows-static.yml): no POSIX
    // locale API, and msvcrt.dll's _snprintf_l prints three-digit exponents
    // (1e+010). The executable never calls setlocale, so the process is in the
    // C locale throughout, and libstdc++'s __USE_MINGW_ANSI_STDIO printf is C99's.
    return std::strtod(s, nullptr);
#else
    static locale_t c = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    return strtod_l(s, nullptr, c);
#endif
}

// snprintf(fmt, x) in the C locale, whatever the process's locale is.
// Any length: a `%f` of a large double runs to hundreds of digits.
std::string format_c(const char *fmt, double x) {
    std::vector<char> buf(64);
    for (;;) {
#if defined(_MSC_VER)
        static _locale_t c = _create_locale(LC_NUMERIC, "C");
        const int n = _snprintf_l(buf.data(), buf.size(), fmt, c, x);
        if (n >= 0 && static_cast<std::size_t>(n) < buf.size()) return buf.data();
        buf.resize(n >= 0 ? static_cast<std::size_t>(n) + 1 : 2 * buf.size());
#elif defined(__MINGW32__)
        // the C locale throughout (strtod_c above)
        const int n = std::snprintf(buf.data(), buf.size(), fmt, x);
        if (n >= 0 && static_cast<std::size_t>(n) < buf.size()) return buf.data();
        buf.resize(n >= 0 ? static_cast<std::size_t>(n) + 1 : 2 * buf.size());
#else
        static locale_t c = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
        locale_t old = uselocale(c);
        const int n = std::snprintf(buf.data(), buf.size(), fmt, x);
        uselocale(old);
        if (n >= 0 && static_cast<std::size_t>(n) < buf.size()) return buf.data();
        buf.resize(n >= 0 ? static_cast<std::size_t>(n) + 1 : 2 * buf.size());
#endif
    }
}

bool digitpart(const std::string &s, std::size_t &k, std::string &out) {
    // digit (["_"] digit)*
    if (k >= s.size() || !(s[k] >= '0' && s[k] <= '9')) return false;
    out += s[k++];
    while (k < s.size()) {
        if (s[k] >= '0' && s[k] <= '9') {
            out += s[k++];
        } else if (s[k] == '_' && k + 1 < s.size() && s[k + 1] >= '0' && s[k + 1] <= '9') {
            out += s[k + 1];
            k += 2;
        } else {
            break;
        }
    }
    return true;
}

bool iequals(const std::string &a, const char *b) {
    std::size_t n = std::strlen(b);
    if (a.size() != n) return false;
    for (std::size_t k = 0; k < n; ++k) {
        char x = a[k];
        if (x >= 'A' && x <= 'Z') x = static_cast<char>(x + 32);
        if (x != b[k]) return false;
    }
    return true;
}

// Python's float(token) (the token has no whitespace: it came from split()).
bool py_float(const std::string &token, double &value) {
    std::size_t k = 0;
    bool negative = false;
    if (k < token.size() && (token[k] == '+' || token[k] == '-')) negative = token[k++] == '-';
    std::string rest = token.substr(k);
    if (iequals(rest, "inf") || iequals(rest, "infinity")) {
        value = negative ? -std::numeric_limits<double>::infinity()
                         : std::numeric_limits<double>::infinity();
        return true;
    }
    if (iequals(rest, "nan")) {
        value = std::copysign(std::numeric_limits<double>::quiet_NaN(), negative ? -1.0 : 1.0);
        return true;
    }
    std::string clean;
    bool int_part = digitpart(token, k, clean);
    bool frac_part = false;
    if (k < token.size() && token[k] == '.') {
        clean += token[k++];
        frac_part = digitpart(token, k, clean);
    }
    if (!int_part && !frac_part) return false;
    if (k < token.size() && (token[k] == 'e' || token[k] == 'E')) {
        clean += 'e';
        ++k;
        if (k < token.size() && (token[k] == '+' || token[k] == '-')) clean += token[k++];
        if (!digitpart(token, k, clean)) return false;
    }
    if (k != token.size()) return false;
    // The grammar above admitted plain decimal only; strtod in the C locale
    // rounds it correctly (glibc, Apple libc and the UCRT alike), overflow
    // to inf and underflow included.
    double v = strtod_c(clean.c_str());
    value = negative ? -v : v;
    return true;
}

// int(round(x)) for a finite x: half to even, exact.
Int py_round(double x) { return Int::from_integral_double(std::nearbyint(x)); }

// format(x, "g") / format(x, "+g")
std::string py_g(double x, bool plus = false) {
    if (std::isnan(x)) return plus ? "+nan" : "nan";
    if (std::isinf(x)) return x > 0 ? (plus ? "+inf" : "inf") : "-inf";
    std::string s = format_c("%g", x);
    if (plus && !std::signbit(x)) s = "+" + s;
    return s;
}

std::string hex_bits(double x) {
    std::uint64_t u;
    std::memcpy(&u, &x, sizeof u);
    char buf[24];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(u));
    return buf;
}

std::string hex_bytes(const std::string &s) {
    static const char *digits = "0123456789abcdef";
    std::string out;
    out.reserve(2 * s.size());
    for (char ch : s) {
        uc c = static_cast<uc>(ch);
        out += digits[c >> 4];
        out += digits[c & 15];
    }
    return out;
}

[[noreturn]] void deck_error(const std::string &utf8_message) {
    throw ParseError(ErrorKind::deck_error, utf8_message);
}

// ============================================================================
// Card lines (`deck/_cards.py`)
// ============================================================================

const char *kFusedFieldStart = "0123456789.+-";

bool fused_start(char c) { return c != '\0' && std::strchr(kFusedFieldStart, c) != nullptr; }

// `parse_card(line)`: false for a blank line.
bool parse_card(const std::string &line, Card &card) {
    std::string stripped = py_strip(line);
    if (stripped.empty()) return false;
    std::vector<std::string> tokens = py_split(replace_char(stripped, ',', ' '));
    if (tokens.empty())
        throw ParseError(ErrorKind::index_error,
                         "card line has no mnemonic, only separators: " + utf8(stripped));
    const std::string &h = tokens[0];
    if (h.size() > 2 && py_isalpha(static_cast<uc>(h[0])) && py_isalpha(static_cast<uc>(h[1])) &&
        fused_start(h[2])) {
        std::string a = h.substr(0, 2), b = h.substr(2);
        tokens[0] = a;
        tokens.insert(tokens.begin() + 1, b);
    }
    std::size_t length = 0;
    std::string mnemonic = py_upper(tokens[0], &length);
    bool alpha = !tokens[0].empty();
    for (char ch : tokens[0]) alpha = alpha && py_isalpha(static_cast<uc>(ch));
    if (length != 2 || !alpha)
        deck_error("CARD'S MNEMONIC CODE TOO SHORT OR MISSING: " + utf8(stripped));
    std::string raw = line;
    while (!raw.empty() && raw.back() == '\n') raw.pop_back();
    card = Card();
    card.mnemonic = mnemonic;
    card.raw = raw;
    // SY (4nec2's symbolic variables): refused by name, so its fields are
    // never converted (`parse_card`'s SY rule)
    if (mnemonic == "CM" || mnemonic == "CE" || mnemonic == "SY") return true;
    std::vector<std::string> fields(tokens.begin() + 1, tokens.end());
    double scratch;
    if (mnemonic == "GN" && !fields.empty() && !py_float(replace_char(replace_char(fields.back(), 'D', 'E'), 'd', 'e'), scratch)) {
        card.has_trailer = true;
        card.trailer = fields.back();
        fields.pop_back();
    }
    for (const std::string &token : fields) {
        double v;
        if (!py_float(replace_char(replace_char(token, 'D', 'E'), 'd', 'e'), v))
            deck_error("NON-NUMERICAL CHARACTER IN FIELD: " + utf8(token) + " on " +
                       utf8(stripped));
        card.values.push_back(v);
    }
    return true;
}

// `deck._nec5.long_exponent_tokens` / `long_exponent_note` (momwire#1964):
// the numeric field tokens with an exponent longer than 20 characters, which
// the licensed NEC-5 engine misreads, and the advisory that names them.
const std::size_t kLongExponentLimit = 20;
const std::size_t kLongExponentShown = 3;

std::vector<std::string> long_exponent_tokens(const std::string &text) {
    std::vector<std::string> found;
    for (const std::string &line : py_splitlines(text)) {
        std::vector<std::string> tokens = py_split(replace_char(py_strip(line), ',', ' '));
        if (tokens.empty()) continue;
        const std::string h = tokens[0];
        if (h.size() > 2 && py_isalpha(static_cast<uc>(h[0])) && py_isalpha(static_cast<uc>(h[1])) &&
            fused_start(h[2])) {
            tokens[0] = h.substr(0, 2);
            tokens.insert(tokens.begin() + 1, h.substr(2));
        }
        const std::string m = py_upper(tokens[0]);
        if (m == "CM" || m == "CE" || m == "SY") continue;
        for (std::size_t k = 1; k < tokens.size(); ++k) {
            const std::string &t = tokens[k];
            if (t.size() <= kLongExponentLimit || t.find_first_of("eEdD") == std::string::npos) continue;
            double v;
            if (!py_float(replace_char(replace_char(t, 'D', 'E'), 'd', 'e'), v)) continue;
            found.push_back(t);
        }
    }
    return found;
}

// UTF-8; empty when there is nothing to say (Python's None)
std::string long_exponent_note(const std::vector<std::string> &tokens) {
    if (tokens.empty()) return std::string();
    std::string shown;
    for (std::size_t k = 0; k < tokens.size() && k < kLongExponentShown; ++k) {
        if (k) shown += ", ";
        shown += utf8(tokens[k]);
    }
    if (tokens.size() > kLongExponentShown)
        shown += " and " + std::to_string(tokens.size() - kLongExponentShown) + " more";
    const bool one = tokens.size() == 1;
    return std::string("the deck writes ") + (one ? "a number" : std::to_string(tokens.size()) + " numbers") +
           " with an exponent in more than " + std::to_string(kLongExponentLimit) + " characters (" + shown +
           "); momwire reads " + (one ? "it" : "each") +
           " as written, but the licensed NEC-5 engine misreads such a number, sometimes silently "
           "(momwire#1964)";
}

// ============================================================================
// The parser (`deck/_nec5.py`'s `_Nec5Parser`)
// ============================================================================

const char *const kVocabulary[] = {"CM", "CE", "GW", "GA", "GH", "CW", "GM", "GX",
                                   "GS", "GE", "GN", "GD", "EX", "LD", "TL", "NT",
                                   "FR", "PQ", "PT", "RP", "XQ", "NE", "NH", "EN"};

const std::map<std::string, std::string> &refused_by_name() {
    static const std::map<std::string, std::string> table = {
        {"GR", "GR (cylindrical symmetry) is not part of this engine's nec5 dialect"},
        {"GC", "GC (tapered wire continuation) is not part of this engine's nec5 "
               "dialect"},
        {"GF", "GF (numerical Green's function) is not part of this engine's nec5 "
               "dialect"},
        {"SM", "SM (multiple-patch surface) is not part of this engine's nec5 dialect, "
               "which models wires only"},
        {"SC", "SC is not a NEC-5 command (it is the NEC-2/NEC-4 patch continuation); "
               "this deck is NEC-2 dialect"},
        {"CP", "CP (coupling request) is not part of this engine's nec5 dialect"},
        {"PL", "PL (plot request) is not part of this engine's nec5 dialect"},
        {"WG", "WG (NGF write request) is not part of this engine's nec5 dialect"},
        {"ZO", "ZO (impedance normalisation) is not part of this engine's nec5 dialect"},
        {"KH", "KH (interaction approximation limit) is not part of this engine's nec5 "
               "dialect"},
        {"EK", "EK (extended thin-wire kernel) is not part of this engine's nec5 "
               "dialect - EZNEC emits no kernel card"},
        {"IS", "IS (insulated sheath) is not part of this engine's nec5 dialect"},
        {"MP", "MP (multiprocessing hint) is not part of this engine's nec5 dialect"},
        {"SY", "SY (4nec2 symbolic variables) is not part of this engine's nec5 dialect"},
        {"NX", "NX (next structure) ends one structure and starts the next; "
               "parse_nec5 reads one structure, so split a chained stream with "
               "split_structures first"},
    };
    return table;
}

int min_fields(const std::string &mnemonic) {
    // `_MIN_FIELDS`: a short card reads its missing trailing fields as 0, as
    // the NEC-5 engine does (momwire 0.79.2); GW keeps its floor, and a bare
    // GE reads as GE 0 (momwire#1698's batch)
    static const std::map<std::string, int> table = {{"GW", 9}};
    auto it = table.find(mnemonic);
    return it == table.end() ? -1 : it->second;
}

const char *kSpSphere =
    "SP (sphere) is not part of this engine's nec5 dialect, which models wires only";
const char *kSpPatch =
    "SP in its NEC-2/NEC-4 surface-patch form is not legal NEC-5 syntax "
    "(NEC-5's SP is a sphere); this deck is NEC-2 dialect";

std::vector<std::string> sp_field_tokens(const Card &card) {
    std::vector<std::string> tokens = py_split(replace_char(py_strip(card.raw), ',', ' '));
    if (tokens.empty()) return {};
    const std::string &h = tokens[0];
    if (h.size() > 2 && py_isalpha(static_cast<uc>(h[0])) && py_isalpha(static_cast<uc>(h[1])) &&
        fused_start(h[2])) {
        std::string a = h.substr(0, 2), b = h.substr(2);
        tokens[0] = a;
        tokens.insert(tokens.begin() + 1, b);
    }
    return std::vector<std::string>(tokens.begin() + 1, tokens.end());
}

bool is_int_literal(const std::string &token) {
    std::size_t k = 0;
    while (k < token.size() && (token[k] == '+' || token[k] == '-')) ++k;
    if (k == token.size()) return false;
    for (; k < token.size(); ++k)
        if (!py_isdigit(static_cast<uc>(token[k]))) return false;
    return true;
}

bool sp_is_sphere(const Card &card) {
    std::vector<std::string> tokens = sp_field_tokens(card);
    if (tokens.size() < 8) return false;
    for (int k = 0; k < 4; ++k)
        if (!is_int_literal(tokens[k])) return false;
    if (card.i(1) < Int(1) || card.i(2) < Int(1) || card.f(7) <= 0) return false;
    return true;
}

std::string S(const Int &v) { return v.str(); }

// --- the geometry cards' arithmetic (momwire#1669) -------------------------
//
// Copies of `_nec4_deck_core.cpp`'s, which this core cannot link against (the
// standalone executables carry this core alone): libm called, never inlined
// or folded, CPython 3.12's `math.dist` and `float ** float`.

#if defined(__GNUC__)
#define MW_NEC5_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define MW_NEC5_NOINLINE __declspec(noinline)
#else
#define MW_NEC5_NOINLINE
#endif

MW_NEC5_NOINLINE double libm_sin(double x) { return std::sin(x); }
MW_NEC5_NOINLINE double libm_cos(double x) { return std::cos(x); }

const double kDeg = 3.141592653589793 / 180.0;  // `_nec2_geometry._DEG`
const double kPi = 3.141592653589793;

struct DoubleLength {
    double hi, lo;
};
DoubleLength dl_fast_sum(double a, double b) {
    double x = a + b;
    double y = (a - x) + b;
    return {x, y};
}
DoubleLength dl_mul(double x, double y) {
    double z = x * y;
    double zz = std::fma(x, y, -z);
    return {z, zz};
}

double vector_norm(int n, double *vec, double max, bool found_nan) {
    double x, h, scale, csum = 1.0, frac1 = 0.0, frac2 = 0.0;
    DoubleLength pr, sm;
    int max_e;
    if (std::isinf(max)) return max;
    if (found_nan) return std::numeric_limits<double>::quiet_NaN();
    if (max == 0.0 || n <= 1) return max;
    std::frexp(max, &max_e);
    if (max_e < -1023) {
        for (int i = 0; i < n; i++) vec[i] /= DBL_MIN;
        return DBL_MIN * vector_norm(n, vec, max / DBL_MIN, found_nan);
    }
    scale = std::ldexp(1.0, -max_e);
    for (int i = 0; i < n; i++) {
        x = vec[i];
        x *= scale;
        pr = dl_mul(x, x);
        sm = dl_fast_sum(csum, pr.hi);
        csum = sm.hi;
        frac1 += pr.lo;
        frac2 += sm.lo;
    }
    h = std::sqrt(csum - 1.0 + (frac1 + frac2));
    pr = dl_mul(-h, h);
    sm = dl_fast_sum(csum, pr.hi);
    csum = sm.hi;
    frac1 += pr.lo;
    frac2 += sm.lo;
    x = csum - 1.0 + (frac1 + frac2);
    h += x / (2.0 * h);
    return h / scale;
}

double dist3(const double *p, const double *q) {
    double diffs[3];
    double max = 0.0;
    bool found_nan = false;
    for (int i = 0; i < 3; i++) {
        double x = std::fabs(p[i] - q[i]);
        diffs[i] = x;
        found_nan = found_nan || std::isnan(x);
        if (x > max) max = x;
    }
    return vector_norm(3, diffs, max, found_nan);
}

// Python's `float ** float` for a finite positive base (`float_pow`).
double py_float_pow(double x, double y) {
    if (y == 0.0) return 1.0;
    if (x == 1.0) return 1.0;
    double r = std::pow(x, y);
    if (std::isinf(r))
        throw ParseError(ErrorKind::overflow_error,
                         "(" + std::to_string(ERANGE) + ", '" + std::strerror(ERANGE) + "')");
    return r;
}

// Python's `int(x)` of a float.
Int py_int(double x) {
    if (std::isnan(x)) throw ParseError(ErrorKind::value_error, "cannot convert float NaN to integer");
    if (std::isinf(x))
        throw ParseError(ErrorKind::overflow_error, "cannot convert float infinity to integer");
    return Int::from_integral_double(std::trunc(x));
}

// Python's `float(n)` of an int that came off a card field (an integral
// double, so exact).
double to_double(const Int &n) {
    return n.fits_i64() ? static_cast<double>(n.i64()) : std::strtod(n.str().c_str(), nullptr);
}

// The most nodes / wires this copy materialises for one GA, GH or GM; past it
// the deck carries `geometry_too_large` and the seam declines it. (Python
// builds them all, which no deck this size finishes doing.)
const long long kMaxGeometry = 10000000;

using Point3 = std::array<double, 3>;

// `deck._nec4.helix_vertices(card)` for a GH of `n` segments: NEC-4.2's
// helix (turns, length, two helix radii; a log spiral between them).
std::vector<Point3> helix_points(const Card &card, long long n) {
    double turns = card.f(2), zlen = card.f(3), r1 = card.f(4), r2 = card.f(5);
    double dn = static_cast<double>(n);
    double q = py_float_pow(r2 / r1, 1.0 / dn);
    double step = 2.0 * kPi * turns / dn;
    if (std::isinf(step)) deck_error(infinite_angle_refusal(card.mnemonic));
    double qn = py_float_pow(q, dn);
    std::vector<Point3> v;
    for (long long k = 0; k <= n; k++) {
        double dk = static_cast<double>(k);
        double qk = py_float_pow(q, dk);
        double rho = r1 * qk;
        double z = q == 1.0 ? zlen * dk / dn : zlen * (1.0 - qk) / (1.0 - qn);
        double a = dk * step;
        v.push_back({rho * libm_cos(a), rho * libm_sin(a), z});
    }
    return v;
}

// --- CW (`deck._nec4._catenary`, momwire#1697): the NEC-5 and NEC-4.2 readers' one copy

MW_NEC5_NOINLINE double libm_sinh(double x) { return std::sinh(x); }
MW_NEC5_NOINLINE double libm_cosh(double x) { return std::cosh(x); }
MW_NEC5_NOINLINE double libm_asinh(double x) { return std::asinh(x); }

// `math.sinh` / `math.cosh`: libm's, and an OverflowError where a finite
// argument overflows.
[[noreturn]] void math_range_error() {
    throw ParseError(ErrorKind::overflow_error, "math range error");
}
double py_sinh(double x) {
    double r = libm_sinh(x);
    if (std::isinf(r) && std::isfinite(x)) math_range_error();
    return r;
}
double py_cosh(double x) {
    double r = libm_cosh(x);
    if (std::isinf(r) && std::isfinite(x)) math_range_error();
    return r;
}

// `math.hypot(x, y)`: CPython 3.12's `vector_norm` of two.
double py_hypot2(double x, double y) {
    double v[2] = {std::fabs(x), std::fabs(y)};
    double max = 0.0;
    bool found_nan = false;
    for (double a : v) {
        found_nan = found_nan || std::isnan(a);
        if (a > max) max = a;
    }
    return vector_norm(2, v, max, found_nan);
}

const double kCwKdMax = 600.0;  // `_CW_KD_MAX`

double cw_sinhc(double x) { return x != 0.0 ? py_sinh(x) / x : 1.0; }

// `_cw_shape`: z(u) and s(u) of the catenary of curvature k through (0, 0)
// and (d, h).
struct CwShape {
    double k, half, c;
    CwShape(double k_, double d, double h) : k(k_), half(0.5 * k_ * d) {
        c = libm_asinh(h / (d * cw_sinhc(half)));
    }
    double z(double u) const { return u * py_sinh(0.5 * k * u - half + c) * cw_sinhc(0.5 * k * u); }
    double s(double u) const { return u * py_cosh(0.5 * k * u - half + c) * cw_sinhc(0.5 * k * u); }
};

// `_bisect`
template <class F>
double cw_bisect(const F &f, double lo, double hi) {
    double f_lo = f(lo);
    for (int it = 0; it < 200; it++) {
        double mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi) break;
        double f_mid = f(mid);
        if ((f_mid > 0.0) == (f_lo > 0.0)) {
            lo = mid;
            f_lo = f_mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

// `_cw_solve_k`: false when g never crosses zero.
template <class G>
bool cw_solve_k(const G &g, double d, const std::vector<double> &signs, double &out) {
    for (double sign : signs) {
        bool have_prev = false;
        double prev_k = 0.0, prev_g = 0.0;
        for (int j = -400; j <= 0; j++) {
            double k = sign * (kCwKdMax / d) * py_float_pow(10.0, static_cast<double>(j) / 25.0);
            double gk;
            try {
                gk = g(k);
            } catch (const ParseError &e) {
                if (e.kind == ErrorKind::overflow_error) continue;
                throw;
            }
            if (gk != gk) continue;  // NaN
            if (gk == 0.0) {
                out = k;
                return true;
            }
            if (have_prev && (gk > 0.0) != (prev_g > 0.0)) {
                out = cw_bisect(g, prev_k, k);
                return true;
            }
            have_prev = true;
            prev_k = k;
            prev_g = gk;
        }
    }
    return false;
}

struct Parser {
    std::vector<std::string> comments;  // UTF-8
    bool has_ce = false;
    std::string ce_text;  // UTF-8
    std::vector<Wire> wires;
    std::map<Int, std::size_t> by_tag;  // the FIRST wire carrying each tag (momwire#1695)
    std::vector<Int> repeated_tags;      // tags more than one GW carries, in order
    std::vector<Card> geometry_cards;
    bool has_gx = false;  // the last GX's plane code and block (momwire#1669)
    long long gx_code = 0;
    std::size_t gx_block = 0;
    bool geometry_too_large = false;
    bool has_ge = false;
    Int ge_flag;
    Int ge_second = -1;
    double join_fraction = 1e-4;  // `_JOIN_FRACTION`, or a geometry TL's TNODE (momwire#2426)
    bool geometry_file = false;
    Ground ground;
    std::vector<Source> sources;
    std::vector<Load> loads;
    std::vector<Conductivity> conductivities;
    std::vector<LoadCardRef> load_cards;
    std::vector<DistributedRLCCard> distributed_rlc;
    std::vector<TransmissionLine> lines;
    std::vector<Network> networks;
    bool has_frequency = false;
    double frequency_mhz = 0;
    std::vector<double> frequencies_mhz;
    bool frequencies_too_many = false;
    std::vector<Request> requests;
    bool has_pq = false;
    Int pq;
    bool has_pt = false;
    Int pt;
    bool saw_en = false;

    const Wire *find(const Int &tag) const {
        auto it = by_tag.find(tag);
        return it == by_tag.end() ? nullptr : &wires[it->second];
    }

    // -- addressing --

    Node address(const Card &card, std::size_t k) {
        const std::string &mn = card.mnemonic;
        Int tag = card.i(k);
        Int written = card.i(k + 1);
        Int node;
        if (written == Int(-1)) {
            node = 0;
        } else if (written.is_zero()) {
            deck_error(mn + " addresses node 0 of tag " + S(tag) +
                       " as a literal 0; this dialect spells node 0 (the wire's end-1 "
                       "boundary) as -1, and a zero connection field is not a node");
        } else if (written.negative()) {
            deck_error(mn + " addresses node " + S(written) + " of tag " + S(tag) +
                       ": -1 is the only negative node spelling in this dialect (it means "
                       "node 0, the wire's end-1 boundary) and no other negative value "
                       "appears in any captured deck");
        } else {
            node = written;
        }
        const Wire *wire = find(tag);
        if (!wire)
            deck_error(mn + " names tag " + S(tag) + ", which no GW card in this deck declares");
        if (node > wire->segment_count)
            deck_error(mn + " addresses node " + S(node) + " of tag " + S(tag) + ", whose " +
                       S(wire->segment_count) + " segments give it nodes 0 to " +
                       S(wire->segment_count) + "; there is no node past the end of a wire");
        return Node{tag, node};
    }

    std::pair<Node, Int> end_coded_address(const Card &card, std::size_t k,
                                           const std::string &field_name,
                                           const std::string &range_note,
                                           bool any_end_code = false) {
        const std::string &mn = card.mnemonic;
        Int end_code = card.i(k + 2);
        if (end_code.is_zero()) {
            Node at = address(card, k);
            return {at, card.i(k + 1).abs()};
        }
        if (any_end_code) return any_end_code_address(card, k, end_code, field_name);
        if (end_code != Int(1) && end_code != Int(2))
            deck_error(mn + " carries " + S(end_code) + " in its " + field_name +
                       " field; this dialect serves 0 (EZNEC's own sign-of-the-"
                       "node-field spelling) and 1 or 2 (antennaknobs' explicit "
                       "end code: " +
                       field_name +
                       " selects the end of the segment "
                       "the middle field names) -- no other value is observed or "
                       "documented" +
                       range_note);
        Int tag = card.i(k);
        Int segment = card.i(k + 1);
        if (segment <= Int(0))
            deck_error(mn + " names segment " + S(segment) + " with an explicit end code (" +
                       S(end_code) +
                       "); the middle field is a positive element number once " + field_name +
                       " selects the end explicitly, and antennaknobs' own writer never emits "
                       "anything else");
        const Wire *wire = find(tag);
        if (!wire)
            deck_error(mn + " names tag " + S(tag) + ", which no GW card in this deck declares");
        if (segment > wire->segment_count)
            deck_error(mn + " addresses segment " + S(segment) + " of tag " + S(tag) +
                       ", which has " + S(wire->segment_count) + " segments");
        Int node = end_code == Int(2) ? segment : segment - Int(1);
        return {Node{tag, node}, segment};
    }

    // `_nec5._Nec5Parser._any_end_code_address` (momwire#1891): LD's nonzero
    // end code as licensed NEC-5 reads it -- 1 is end 1 of segment |LDTAGF|,
    // any other nonzero value end 2, the middle field's sign ignored
    std::pair<Node, Int> any_end_code_address(const Card &card, std::size_t k,
                                              const Int &end_code,
                                              const std::string &field_name) {
        const std::string &mn = card.mnemonic;
        Int tag = card.i(k);
        Int written = card.i(k + 1);
        if (written.is_zero())
            deck_error(mn + " names segment 0 with " + S(end_code) + " in its " + field_name +
                       " field; once " + field_name +
                       " is nonzero the middle field is an element number, and NEC-5 "
                       "refuses 0 there");
        Int segment = written.abs();
        const Wire *wire = find(tag);
        if (!wire)
            deck_error(mn + " names tag " + S(tag) + ", which no GW card in this deck declares");
        if (segment > wire->segment_count)
            deck_error(mn + " addresses segment " + S(segment) + " of tag " + S(tag) +
                       ", which has " + S(wire->segment_count) + " segments");
        Int node = end_code == Int(1) ? segment - Int(1) : segment;
        return {Node{tag, node}, segment};
    }

    std::pair<Node, Int> load_address(const Card &card, std::size_t k) {
        return end_coded_address(card, k, "LDTAGT",
                                 ", and a discrete load is one point, never a range "
                                 "(a range is one LD card per element)",
                                 true);
    }

    // -- geometry --

    void gw(const Card &card) {
        Int tag = card.i(0);
        geometry_cards.push_back(card);
        // a repeated tag is served as the licensed NEC-5 reads it: an address
        // names the first wire carrying it (`_nec5._Nec5Parser._gw`, momwire#1695)
        if (find(tag) &&
            std::find(repeated_tags.begin(), repeated_tags.end(), tag) == repeated_tags.end())
            repeated_tags.push_back(tag);
        Int segments = card.i(1);
        if (segments < Int(1))
            deck_error("GW tag " + S(tag) + " asks for " + S(segments) +
                       " segments; a wire needs at least 1");
        Wire w;
        w.tag = tag;
        w.segment_count = segments;
        for (int d = 0; d < 3; ++d) {
            w.end1[d] = card.f(2 + d);
            w.end2[d] = card.f(5 + d);
        }
        w.radius = card.f(8);
        wires.push_back(w);
        by_tag.emplace(tag, wires.size() - 1);
    }

    // -- the geometry cards 4nec2 writes (`_nec5._Nec5Parser`, momwire#1669) --

    void open_geometry(const Card &card) {
        if (has_ge)
            deck_error(card.mnemonic +
                       " arrives after GE; GE closes the geometry section, so every geometry "
                       "card comes before it");
        geometry_cards.push_back(card);
    }

    void add_wire(const Wire &w, const Card &card) {
        if (find(w.tag))
            deck_error(card.mnemonic + " gives a wire tag " + S(w.tag) +
                       ", which another wire already carries; this engine's nec5 dialect gives "
                       "each wire its own tag, because a node address names one wire's segment "
                       "boundary and a tag group has no single wire to count along (a GM or GX "
                       "with a tag increment of 0 copies every wire onto its own tag)");
        wires.push_back(w);
        by_tag[w.tag] = wires.size() - 1;
    }

    static Wire bent(const Int &tag, const Int &segments, const std::vector<Point3> &v,
                     double radius) {
        Wire w;
        w.tag = tag;
        w.segment_count = segments;
        for (int d = 0; d < 3; ++d) {
            w.end1[d] = v.front()[d];
            w.end2[d] = v.back()[d];
        }
        w.radius = radius;
        w.path = v;
        return w;
    }

    // A count past what this copy materialises: the deck is flagged and the
    // card builds nothing.
    bool too_large(const Int &n) {
        if (n.fits_i64() && n.i64() <= kMaxGeometry) return false;
        geometry_too_large = true;
        return true;
    }

    // `deck._nec2_geometry.arc_vertices(card, "nec5")` and `_ga`
    void ga(const Card &card) {
        open_geometry(card);
        Int n_seg = card.i(1);
        double radius = card.f(2), first = card.f(3), last = card.f(4);
        if (n_seg < Int(1)) deck_error("GA segment count must be >= 1, got " + S(n_seg));
        if (radius <= 0.0) deck_error("GA needs a positive arc radius (F1), got " + py_g(radius));
        if (first == last)
            deck_error("GA from " + py_g(first) + " to " + py_g(last) +
                       " degrees has no length; the arc's two angles (F2, F3) must differ");
        if (std::fabs(last - first) >= 360.00001)
            deck_error("GA from " + py_g(first) + " to " + py_g(last) + " degrees sweeps " +
                       py_g(std::fabs(last - first)) +
                       " degrees, which NEC-5 stops on (ARC ANGLE EXCEEDS 360 DEGREES); a closed "
                       "loop is an arc of less than 360 degrees closed by its own end segments");
        if (card.f(5) <= 0.0)
            deck_error("GA needs a positive wire radius (F4), got " + py_g(card.f(5)) +
                       "; this engine's nec5 dialect has no tapered arc");
        if (too_large(n_seg)) return;
        const long long n = n_seg.i64();
        double step = (last - first) * kDeg / static_cast<double>(n);
        double start = first * kDeg;
        std::vector<Point3> v;
        for (long long k = 0; k <= n; k++) {
            double a = start + static_cast<double>(k) * step;
            v.push_back({radius * libm_cos(a), 0.0, radius * libm_sin(a)});
        }
        add_wire(bent(card.i(0), card.i(1), v, card.f(5)), card);
    }

    // `_nec5._Nec5Parser._gh`, then `deck._nec4.helix_vertices`
    void gh(const Card &card) {
        open_geometry(card);
        Int n_seg = card.i(1);
        double turns = card.f(2);
        double r1 = card.f(4), r2 = card.f(5), w1 = card.f(6), w2 = card.f(7);
        if (n_seg < Int(1)) deck_error("GH segment count must be >= 1, got " + S(n_seg));
        if (turns == 0.0)
            deck_error("GH with zero turns has no length: this engine's nec5 dialect reads F1 as "
                       "the number of turns, as NEC-5 does, and NEC-5 stops on a zero-length "
                       "element");
        if (r1 <= 0.0 || r2 <= 0.0)
            deck_error("GH needs a positive helix radius at both ends (F3, F4), got " + py_g(r1) +
                       " and " + py_g(r2));
        if (w1 <= 0.0 || w2 <= 0.0)
            deck_error("GH needs a positive wire radius at both ends (F5, F6), got " + py_g(w1) +
                       " and " + py_g(w2) +
                       "; this engine's nec5 dialect reads NEC-5's GH (turns, length, two helix "
                       "radii, two wire radii), not NEC-2's");
        if (w1 != w2)
            deck_error("GH with two wire radii (" + py_g(w1) + " and " + py_g(w2) +
                       ", F5 and F6) tapers its wire along the helix; this engine's nec5 dialect "
                       "gives a wire one radius, so it serves a GH whose two wire radii are equal");
        if (too_large(n_seg)) return;
        add_wire(bent(card.i(0), card.i(1), helix_points(card, n_seg.i64()), w1), card);
    }

    // `_nec5._Nec5Parser._cw`, through `deck._nec4.catenary_vertices`
    void cw(const Card &card) {
        open_geometry(card);
        double length = 0.0;
        std::vector<Point3> v = catenary_points(card, kMaxGeometry, &length);
        if (v.empty()) {
            geometry_too_large = true;
            return;
        }
        add_wire(bent(card.i(0), card.i(1), v, card.f(8)), card);
    }

    // `_nec5._Nec5Parser._moved`: one wire through a point map, retagged.
    template <class F>
    static Wire moved(const Wire &w, F xf, const Int &tag) {
        Wire out = w;
        out.tag = tag;
        xf(w.end1, out.end1);
        xf(w.end2, out.end2);
        for (std::size_t k = 0; k < w.path.size(); ++k) xf(w.path[k].data(), out.path[k].data());
        if (!out.path.empty()) {
            for (int d = 0; d < 3; ++d) {
                out.end1[d] = out.path.front()[d];
                out.end2[d] = out.path.back()[d];
            }
        }
        return out;
    }

    void reindex() {
        by_tag.clear();
        for (std::size_t k = 0; k < wires.size(); ++k) by_tag.emplace(wires[k].tag, k);
    }

    // `_nec5._Nec5Parser._repeated_tag_refusal`
    std::string repeated_tag_refusal() const {
        for (const Int &tag : repeated_tags) {
            std::string why;
            if (!lines.empty() || !networks.empty()) {
                why = "a TL or NT card";
            } else if (ground.kind != Ground::free_space) {
                bool below = false;
                for (const Wire &w : wires) {
                    if (!(w.tag == tag)) continue;
                    double lo = std::min(w.end1[2], w.end2[2]);
                    for (const auto &p : w.path) lo = std::min(lo, p[2]);
                    below = below || lo < 0.0;
                }
                if (!below) continue;
                why = "a wire carrying tag " + S(tag) + " below the ground at z = 0";
            } else {
                continue;
            }
            return "GW declares tag " + S(tag) +
                   " on more than one wire; this engine's nec5 dialect serves a repeated tag as "
                   "the licensed NEC-5 reads it (an address on the tag names the first wire "
                   "carrying it, a tag-wide load every one) in a deck with no TL or NT card and "
                   "no such wire below a ground, and this deck has " + why;
        }
        return "";
    }

    // `_nec5._Nec5Parser._gm` and `deck._nec2_geometry.gm_transform`
    void gm(const Card &card) {
        open_geometry(card);
        for (std::size_t k = 9; k < card.values.size(); ++k)
            if (card.f(k) != 0.0)
                deck_error("GM carries " + py_g(card.f(k)) + " in field " + std::to_string(k + 1) +
                           "; this engine's nec5 dialect reads GM's nine fields (ITGI, NRPT, three "
                           "rotations, three translations, ITS) and nothing after them");
        Int itgi = card.i(0), nrpt = card.i(1);
        Int its = py_int(card.f(8) + 0.5);
        if (nrpt < Int(0)) deck_error("GM asks for " + S(nrpt) + " copies; NRPT is 0 or more");
        std::size_t first = 0;
        if (its > Int(0)) {
            bool found = false;
            for (std::size_t k = 0; k < wires.size() && !found; ++k)
                if (wires[k].tag == its) {
                    first = k;
                    found = true;
                }
            if (!found)
                deck_error("GM starts its block at tag " + S(its) +
                           " (ITS), which no wire before it carries");
        }
        double rox = card.f(2) * kDeg, roy = card.f(3) * kDeg, roz = card.f(4) * kDeg;
        double xs = card.f(5), ys = card.f(6), zs = card.f(7);
        if (std::isinf(rox) || std::isinf(roy) || std::isinf(roz))
            deck_error(infinite_angle_refusal(card.mnemonic));  // `gm_transform`
        double sps = libm_sin(rox), cps = libm_cos(rox);
        double sth = libm_sin(roy), cth = libm_cos(roy);
        double sph = libm_sin(roz), cph = libm_cos(roz);
        const double m[3][3] = {
            {cph * cth, cph * sth * sps - sph * cps, cph * sth * cps + sph * sps},
            {sph * cth, sph * sth * sps + cph * cps, sph * sth * cps - cph * sps},
            {-sth, cth * sps, cth * cps},
        };
        auto xf = [&](const double *p, double *out) {
            double q[3];
            q[0] = p[0] * m[0][0] + p[1] * m[0][1] + p[2] * m[0][2] + xs;
            q[1] = p[0] * m[1][0] + p[1] * m[1][1] + p[2] * m[1][2] + ys;
            q[2] = p[0] * m[2][0] + p[1] * m[2][1] + p[2] * m[2][2] + zs;
            out[0] = q[0];
            out[1] = q[1];
            out[2] = q[2];
        };
        auto tag_of = [&](const Wire &w) { return w.tag.is_zero() ? Int(0) : w.tag + itgi; };
        std::vector<Wire> block(wires.begin() + static_cast<std::ptrdiff_t>(first), wires.end());
        if (nrpt.is_zero()) {
            wires.erase(wires.begin() + static_cast<std::ptrdiff_t>(first), wires.end());
            reindex();
            for (const Wire &w : block) add_wire(moved(w, xf, tag_of(w)), card);
            return;
        }
        if (too_large(nrpt)) return;
        const long long repeats = nrpt.i64();
        if (!block.empty() && repeats > kMaxGeometry / static_cast<long long>(block.size())) {
            geometry_too_large = true;
            return;
        }
        for (long long r = 0; r < repeats; ++r) {
            std::vector<Wire> next;
            next.reserve(block.size());
            for (const Wire &w : block) next.push_back(moved(w, xf, tag_of(w)));
            block = next;
            for (const Wire &w : block) add_wire(w, card);
        }
    }

    // `_nec5._Nec5Parser._gx`
    void gx(const Card &card) {
        open_geometry(card);
        Int code_int = card.i(1);
        static const long long kCodes[] = {0, 1, 10, 11, 100, 101, 110, 111};
        bool ok = false;
        for (long long c : kCodes) ok = ok || code_int == Int(c);
        if (!ok)
            deck_error("GX carries " + S(code_int) +
                       " as its plane code; this engine's nec5 dialect reads one digit per "
                       "plane, 0 or 1 (100 X = 0, 010 Y = 0, 001 Z = 0), as 4nec2 writes it");
        const long long code = code_int.i64();
        struct Plane {
            int axis;
            long long flag;
            const char *name;
        };
        const Plane planes[3] = {
            {2, code % 10, "Z = 0"}, {1, (code / 10) % 10, "Y = 0"}, {0, (code / 100) % 10, "X = 0"}};
        Int increment = card.i(0);
        has_gx = true;
        gx_code = code;
        gx_block = wires.size();
        for (const Plane &pl : planes) {
            if (!pl.flag) continue;
            const int axis = pl.axis;
            std::vector<Wire> images;
            for (const Wire &w : wires) {
                std::vector<Point3> nodes = w.path;
                if (nodes.empty())
                    nodes = {Point3{w.end1[0], w.end1[1], w.end1[2]},
                             Point3{w.end2[0], w.end2[1], w.end2[2]}};
                for (std::size_t k = 0; k + 1 < nodes.size(); ++k) {
                    double e1 = nodes[k][axis], e2 = nodes[k + 1][axis];
                    if (std::fabs(e1) + std::fabs(e2) <= 1.0e-5 || e1 * e2 < -1.0e-6)
                        deck_error("GX reflects tag " + S(w.tag) + " in the " + pl.name +
                                   " plane, which the wire lies in or crosses; its image would "
                                   "land on the wire itself, and NEC-5 stops on it (GEOMETRY DATA "
                                   "ERROR)");
                }
                auto mirror = [axis](const double *p, double *out) {
                    double q[3] = {p[0], p[1], p[2]};
                    q[axis] = -q[axis];
                    out[0] = q[0];
                    out[1] = q[1];
                    out[2] = q[2];
                };
                Int tag = w.tag.is_zero() ? Int(0) : w.tag + increment;
                images.push_back(moved(w, mirror, tag));
            }
            for (const Wire &image : images) add_wire(image, card);
            increment = increment + increment;
        }
    }

    // `_nec5._Nec5Parser._gs`
    void gs(const Card &card) {
        open_geometry(card);
        double factor = card.f(2);
        if (factor <= 0.0)
            deck_error("GS scales by " + py_g(factor) +
                       "; this engine's nec5 dialect serves a positive scale factor");
        for (Wire &w : wires) {
            for (int d = 0; d < 3; ++d) {
                w.end1[d] = w.end1[d] * factor;
                w.end2[d] = w.end2[d] * factor;
            }
            w.radius = w.radius * factor;
            for (Point3 &p : w.path)
                for (int d = 0; d < 3; ++d) p[d] = p[d] * factor;
        }
    }

    // `_nec5._Nec5Parser._pt`
    void pt_card(const Card &card) {
        Int flag = card.i(0);
        Int rest[3] = {card.i(1), card.i(2), card.i(3)};
        bool any = !rest[0].is_zero() || !rest[1].is_zero() || !rest[2].is_zero();
        if ((flag != Int(-1) && !flag.is_zero()) || (flag.is_zero() && any))
            deck_error("PT " + S(flag) + " " + S(rest[0]) + " " + S(rest[1]) + " " + S(rest[2]) +
                       " is not served by this engine's nec5 dialect, which reads PT -1 (no Wire "
                       "Currents table, as 4nec2's NEC-5 package writes it) and PT 0 (the table, "
                       "as with no PT)");
        pt = flag;
        has_pt = true;
    }

    void ge(const Card &card) {
        ge_flag = card.i(0);
        has_ge = true;
        ge_second = card.i(1);
        // GE's third field (momwire#1488): nonzero asks for a `.GMO` file.
        geometry_file = !card.i(2).is_zero();
    }

    // -- ground --

    void mu(const Card &card, double &re, double &im) {
        re = card.f(6);
        im = card.f(7);
        if (re == 0.0 && im == 0.0) {
            re = 1.0;
            im = 0.0;
        }
        if (re != 1.0 || im != 0.0)
            deck_error(card.mnemonic + " asks for a ground of relative permeability " +
                       py_g(re) + py_g(im, true) +
                       "j; this engine has no magnetic ground and serves mu_r = 1 only "
                       "(EZNEC writes 1.,0. on every ground card it emits)");
    }

    void sommerfeld_file(const Card &card) {
        if (!card.has_trailer || card.trailer == "NOFILE") return;
        deck_error("GN names a Sommerfeld-table file " + utf8(card.trailer) +
                   "; this engine computes its own Sommerfeld solution and serves only "
                   "NOFILE, the name NEC-5 takes to skip writing the table");
    }

    void refuse_file_trailer(const Card &card, const Int &code) {
        if (card.has_trailer)
            deck_error("GN " + S(code) + " carries a trailing token " + utf8(card.trailer) +
                       "; only a finite ground (GN 0 / GN 2) carries the Sommerfeld-table "
                       "file field");
    }

    void gn(const Card &card) {
        Int code = card.i(0);
        if (code == Int(-1)) {
            refuse_file_trailer(card, code);
            ground = Ground();
            return;
        }
        if (code == Int(1)) {
            refuse_file_trailer(card, code);
            ground = Ground();
            ground.kind = Ground::perfect;
            return;
        }
        if (code == Int(0) || code == Int(2)) {
            if (card.values.size() < 5)
                deck_error("GN " + S(code) + " carries " + std::to_string(card.values.size()) +
                           " fields; a finite ground needs its relative permittivity (field 5): "
                           "the NEC-5 engine reads a missing one as 0 and answers NaN");
            sommerfeld_file(card);
            Ground g;
            g.kind = Ground::sommerfeld;
            g.eps_r = card.f(4);
            g.sigma = card.f(5);
            mu(card, g.mu_re, g.mu_im);
            g.spelling = code;
            ground = g;
            return;
        }
        deck_error("GN type " + S(code) +
                   " is not part of this engine's nec5 dialect, which serves GN -1 (free "
                   "space), GN 1 (perfect), and GN 0 / GN 2 (finite ground, Sommerfeld "
                   "solution)");
    }

    void gd(const Card &card) {
        Int ix = card.i(0);
        if (ix == Int(-1)) {
            ground = Ground();
            return;
        }
        double sigma = card.f(5);
        Ground g;
        g.kind = Ground::mininec;
        g.ix = ix;
        g.eps_r = card.f(4);
        g.sigma = sigma;
        mu(card, g.mu_re, g.mu_im);
        g.sigma_sets_im_epsc = sigma < 0.0;
        ground = g;
    }

    // -- excitation, loading, networks --

    void ex(const Card &card) {
        Int kind = card.i(0);
        if (kind != Int(0) && kind != Int(4))
            deck_error("EX type " + S(kind) +
                       " is not part of this engine's nec5 dialect, which serves EX 4 "
                       "(elementary current source) and EX 0 (voltage source) - the two "
                       "EZNEC's source-type setting picks between");
        double re = card.f(4), im = card.f(5);
        if (kind.is_zero() && re == 0.0 && im == 0.0) {
            re = 1.0;
            im = 0.0;
        }
        std::pair<Node, Int> at = end_coded_address(card, 1, "EX's own end-code field", "");
        Source s;
        s.kind = kind;
        s.at = at.first;
        s.drive_re = re;
        s.drive_im = im;
        s.end_code = card.i(3);
        s.printed_location = at.second;
        sources.push_back(s);
    }

    void ld(const Card &card) {
        Int kind = card.i(0);
        if (kind == Int(5)) {
            ld5(card);
            return;
        }
        if (kind == Int(2) || kind == Int(3)) {
            ld23(card);
            return;
        }
        if (kind != Int(0) && kind != Int(1) && kind != Int(4))
            deck_error("LD type " + S(kind) +
                       " is not part of this engine's nec5 dialect, whose loading is LD 0 / "
                       "LD 1 (series / parallel RLC, evaluated to an impedance at the deck's "
                       "own frequency - momwire#1085), LD 2 / LD 3 (per-unit-length RLC - "
                       "momwire#1088), LD 4 (fixed impedance) or LD 5 (wire conductivity)");
        std::pair<Node, Int> at = load_address(card, 1);
        Int end_code = card.i(3);
        LoadSpec spec;
        bool noop;
        if (kind == Int(4)) {
            spec.kind = "fixed";
            spec.r = card.f(4);
            spec.x = card.f(5);
            noop = spec.r == 0.0 && spec.x == 0.0;
        } else {
            const std::string why =
                ld_rlc_refusal(!kind.is_zero(), card.f(4), card.f(5), card.f(6));
            if (!why.empty()) deck_error(why);
            spec.kind = kind.is_zero() ? "series" : "parallel";
            spec.r = card.f(4);
            spec.l = card.f(5);
            spec.c = card.f(6);
            noop = spec.r == 0.0 && spec.l == 0.0 && spec.c == 0.0;
        }
        if (noop) return;
        Load load;
        load.at = at.first;
        load.spec = spec;
        load.end_code = end_code;
        load.printed_location = at.second;
        loads.push_back(load);
        load_cards.push_back({LoadCardRef::load, loads.size() - 1});
    }

    void wire_boundaries(std::vector<Int> &starts, std::vector<Int> &ends) const {
        Int at = 1;
        for (const Wire &w : wires) {
            starts.push_back(at);
            at = at + w.segment_count;
            ends.push_back(at - Int(1));
        }
    }

    std::vector<Int> wires_in_absolute_range(const Int &first, const Int &last) const {
        std::vector<Int> starts, ends, out;
        wire_boundaries(starts, ends);
        for (std::size_t k = 0; k < wires.size(); ++k)
            if (first <= starts[k] && ends[k] <= last) out.push_back(wires[k].tag);
        return out;
    }

    std::pair<Int, Int> material_range(const std::string &card, const std::string &what,
                                       const Int &tag, const Int &first, const Int &last) {
        if (tag.is_zero()) {
            Int total = 0;
            for (const Wire &w : wires) total = total + w.segment_count;
            if (first.is_zero() && last.is_zero()) return {Int(1), total};
            std::vector<Int> starts, ends;
            wire_boundaries(starts, ends);
            bool in_starts = std::find(starts.begin(), starts.end(), first) != starts.end();
            bool in_ends = std::find(ends.begin(), ends.end(), last) != ends.end();
            if (in_starts && in_ends && first <= last) return {first, last};
            std::string spans;
            for (std::size_t k = 0; k < starts.size(); ++k) {
                if (k) spans += ", ";
                spans += S(starts[k]) + "-" + S(ends[k]);
            }
            deck_error(card + " addresses tag 0 (whole structure) segments " + S(first) +
                       " to " + S(last) +
                       ", which does not start and end on wire boundaries (this deck's wires "
                       "span " +
                       spans + "); this engine serves the full range 1 to " + S(total) +
                       ", NEC's ordinary ``0,0`` wildcard, or a run of whole wires (EZNEC's "
                       "own spelling stops before its virtual wires, momwire#1096) - a span "
                       "that splits a wire has no captured or written precedent");
        }
        const Wire *wire = find(tag);
        if (!wire)
            deck_error(card + " names tag " + S(tag) + ", which no GW card in this deck declares");
        if (first.is_zero() && last.is_zero()) return {Int(1), wire->segment_count};
        if (first != Int(1) || last != wire->segment_count)
            deck_error(card + " addresses tag " + S(tag) + " segments " + S(first) + " to " +
                       S(last) + "; wire " + S(tag) + " has " + S(wire->segment_count) +
                       " segments and this engine's " + what +
                       " covers whole wires only, the full range 1 to " +
                       S(wire->segment_count) + " or the ``0,0`` wildcard for it");
        return {first, last};
    }

    void ld23(const Card &card) {
        Int kind = card.i(0);
        std::string name = "LD " + S(kind);
        Int tag = card.i(1);
        Int first = card.i(2);
        Int last = card.i(3);
        double r = card.f(4), l = card.f(5), c = card.f(6);
        if (c != 0.0)
            deck_error(name + " asks for a capacitance of " + py_g(c) +
                       " in its per-unit-length RLC, which this engine does not serve: NEC "
                       "scales that field BY the segment length rather than per unit length "
                       "(measured on nec2c and against our licensed materials), so the wire's "
                       "per-metre impedance would carry a 1/(jw C d^2) term that changes when "
                       "the deck is re-segmented - the resistance and inductance fields ARE "
                       "per unit length and are served (momwire#1088)");
        if (r < 0.0 || l < 0.0)
            deck_error(name + " asks for a negative per-unit-length " +
                       (r < 0.0 ? "resistance" : "inductance") + " (" + py_g(r) + ", " +
                       py_g(l) +
                       "); a passive distributed loading is non-negative and this engine "
                       "refuses it at the card rather than let an unobserved value reach the "
                       "solver");
        std::pair<Int, Int> range = material_range(name, "per-unit-length RLC", tag, first, last);
        if (r == 0.0 && l == 0.0) return;
        DistributedRLCCard rec;
        rec.tag = tag;
        rec.segment_from = range.first;
        rec.segment_thru = range.second;
        rec.spec.kind = kind == Int(2) ? "series" : "parallel";
        rec.spec.r = r;
        rec.spec.l = l;
        distributed_rlc.push_back(rec);
        load_cards.push_back({LoadCardRef::distributed_rlc, distributed_rlc.size() - 1});
    }

    void ld5(const Card &card) {
        Int tag = card.i(1);
        Int first = card.i(2);
        Int last = card.i(3);
        double sigma = card.f(4);
        if (sigma <= 0.0)
            deck_error("LD 5 asks for a conductivity of " + py_g(sigma) +
                       " S/m; a material's conductivity must be positive "
                       "(`wire_internal_impedance`, which this value eventually reaches, "
                       "refuses the same way) and this engine refuses it at the card rather "
                       "than let an unobserved value reach the solver");
        double mu = card.f(5);
        if (mu == 0.0) mu = 1.0;
        if (mu != 1.0)
            deck_error("LD 5 asks for a relative permeability of " + py_g(mu) +
                       "; this engine's wire internal-impedance model has no permeability "
                       "parameter (`wire_internal_impedance` hard-codes vacuum permeability) "
                       "and refuses a non-unity value rather than silently modelling it as "
                       "copper");
        std::pair<Int, Int> range =
            material_range("LD 5", "per-wire conductivity", tag, first, last);
        Conductivity rec;
        rec.tag = tag;
        rec.segment_from = range.first;
        rec.segment_thru = range.second;
        rec.sigma = sigma;
        conductivities.push_back(rec);
        load_cards.push_back({LoadCardRef::conductivity, conductivities.size() - 1});
    }

    // `_Nec5Parser._geometry_tl` (momwire#2426)
    void geometry_tl(const Card &card) {
        card.i(0);
        card.i(1);
        const double tnode = card.f(2);
        if (!std::isfinite(tnode))
            deck_error("geometry tolerance card TL needs a finite TNODE (field 3, the connection "
                       "tolerance as a fraction of the segment length at a node), got " +
                       py_g(tnode) + "; before GE, TL is the tolerance card, not a transmission line");
        if (tnode > 1.0)  // `_MAX_TNODE`
            deck_error("geometry tolerance card TL asks for a tolerance of " + py_g(tnode) +
                       " times the segment length, which leaves an element with no edge length: "
                       "NEC-5 stops on it, reporting that the edge length of an element is zero "
                       "after applying the tolerance");
        geometry_cards.push_back(card);
        // a missing, zero or negative TNODE is NEC-5's default (`_JOIN_FRACTION`)
        join_fraction = tnode > 0.0 ? tnode : 1e-4;
    }

    void tl(const Card &card) {
        Node a = address(card, 0);
        Node b = address(card, 2);
        double z0 = card.f(4);
        if (z0 == 0.0)
            deck_error("TL with a zero characteristic impedance is not a transmission line; "
                       "Z0 must be nonzero, and its SIGN - not its magnitude - is what "
                       "selects a crossed line");
        TransmissionLine t;
        t.end_a = a;
        t.end_b = b;
        t.z0 = z0;
        t.length_m = card.f(5);
        for (int s = 0; s < 4; ++s) t.shunt[s] = card.f(6 + s);
        lines.push_back(t);
    }

    void nt(const Card &card) {
        Network n;
        n.end_a = address(card, 0);
        n.end_b = address(card, 2);
        n.y11[0] = card.f(4);
        n.y11[1] = card.f(5);
        n.y12[0] = card.f(6);
        n.y12[1] = card.f(7);
        n.y22[0] = card.f(8);
        n.y22[1] = card.f(9);
        networks.push_back(n);
    }

    // -- requests --

    // `_fr`: one frequency, or a stepped list of them (momwire#1508): I2
    // frequencies from F, each the last plus dF (I1 0) or times dF (I1 1),
    // accumulated one step at a time (`_stepped_frequencies`).
    void fr(const Card &card) {
        Int n = card.i(1);
        frequency_mhz = card.f(4);
        has_frequency = true;
        frequencies_mhz.clear();
        frequencies_too_many = false;
        if (n <= Int(1)) return;
        Int stepping = card.i(0);
        if (stepping != Int(0) && stepping != Int(1))
            deck_error("FR stepping type " + S(stepping) +
                       " is not one NEC defines; 0 steps the frequency by adding the "
                       "increment and 1 by multiplying by it");
        const double first = card.f(4), step = card.f(5);
        const bool multiplicative = stepping == Int(1);
        // Python builds the whole tuple; past this count it would take
        // gigabytes, and the seam declines such a deck by name instead.
        const long long cap = 1000000;
        if (!n.fits_i64() || n.i64() > cap) {
            frequencies_too_many = true;
            frequencies_mhz.push_back(first);
            return;
        }
        const long long count = n.i64();
        frequencies_mhz.reserve(static_cast<std::size_t>(count));
        frequencies_mhz.push_back(first);
        for (long long k = 1; k < count; ++k) {
            const double last = frequencies_mhz.back();
            frequencies_mhz.push_back(multiplicative ? last * step : last + step);
        }
    }

    static Int at_least_one(const Int &v) { return v < Int(1) ? Int(1) : v; }

    // `_RP_XNDA` (momwire#1503): X = 1, N = 0 to 5 (no table, or a
    // NORMALIZED GAIN table), D = 0 or 1, averaging A = 0 to 3.
    static bool rp_xnda_served(const Int &xnda) {
        if (!xnda.fits_i64()) return false;
        const long long v = xnda.i64();
        if (v < 1000 || v > 1513) return false;
        const long long n = v / 100 % 10, d = v / 10 % 10, a = v % 10;
        return n <= 5 && d <= 1 && a <= 3;
    }

    // `_rp_xnda_refusal`: which digit asks for what, and what to set instead.
    static std::string rp_xnda_refusal(const Int &xnda) {
        const std::string served =
            "this engine prints XNDA 1NDA: vertical and horizontal gains (X = 1), "
            "no normalized-gain table or NEC's major axis, minor axis, vertical, "
            "horizontal or total one (N = 0 to 5), power or directive gain "
            "(D = 0 or 1), and averaging A = 0 to 3";
        if (xnda < Int(0) || xnda > Int(9999))
            return "RP 0 with XNDA " + S(xnda) + " is not an XNDA this engine reads; " + served;
        const long long v = xnda.i64();
        const long long x = v / 1000, n = v / 100 % 10, d = v / 10 % 10;
        std::vector<std::string> asks;
        if (x == 0)
            asks.push_back("major / minor axis gains (X = 0)");
        else if (x != 1)
            asks.push_back("output format X = " + std::to_string(x));
        if (n > 5)
            asks.push_back("normalization N = " + std::to_string(n) + ", which NEC does not define");
        if (d != 0 && d != 1) asks.push_back("gain type D = " + std::to_string(d));
        if (asks.empty()) asks.push_back("averaging A = " + std::to_string(v % 10));
        std::string joined;
        for (size_t i = 0; i < asks.size(); ++i) joined += (i ? " and " : "") + asks[i];
        return "RP 0 with XNDA " + S(xnda) + " asks for " + joined +
               ", which this engine does not print; " + served +
               ".  In 4nec2, set Generate > Far Field's Expert settings to X = 1 "
               "(vertical / horizontal)";
    }

    void rp(const Card &card) {
        Int mode = card.i(0);
        if (!mode.is_zero())
            deck_error("RP mode " + S(mode) +
                       " is not part of this engine's nec5 dialect, which serves RP 0 (the "
                       "normal far-field request) alone");
        Int xnda = card.i(3);
        if (!rp_xnda_served(xnda))
            deck_error(rp_xnda_refusal(xnda));
        Request r;
        r.kind = Request::far_field;
        r.mode = mode;
        r.n_theta = at_least_one(card.i(1));
        r.n_phi = at_least_one(card.i(2));
        r.xnda = xnda;
        r.theta0_deg = card.f(4);
        r.phi0_deg = card.f(5);
        r.d_theta_deg = card.f(6);
        r.d_phi_deg = card.f(7);
        r.range_m = card.f(8);
        r.gnor_db = card.f(9);
        requests.push_back(r);
    }

    void ne(const Card &card) {
        Int coordinates = card.i(0);
        if (coordinates != Int(0) && coordinates != Int(1))
            deck_error(card.mnemonic + " coordinate system " + S(coordinates) +
                       " is not one this engine reads; the grid is rectangular (0: X, Y, Z "
                       "in metres) or spherical (1: R in metres, then theta from the zenith "
                       "and phi from +x, in degrees)");
        Request r;
        r.kind = Request::near_field;
        r.coordinates = coordinates;
        for (int d = 0; d < 3; ++d) r.counts[d] = at_least_one(card.i(1 + d));
        for (int d = 0; d < 3; ++d) {
            r.origin[d] = card.f(4 + d);
            r.step[d] = card.f(7 + d);
        }
        r.magnetic = card.mnemonic == "NH";
        requests.push_back(r);
    }

    // -- the loop --

    void feed_lines(const std::vector<std::string> &ls, std::size_t from, std::size_t to) {
        if (saw_en) return;
        Card c;
        for (std::size_t k = from; k < to; ++k) {
            if (!parse_card(ls[k], c)) continue;
            if (c.mnemonic == "EN") {
                saw_en = true;
                break;
            }
            card(c);
        }
    }

    void close() {
        if (!saw_en)
            deck_error("deck has no EN card; every deck EZNEC writes terminates with one, so a "
                       "deck that ends without EN is truncated");
    }

    void card(const Card &c) {
        const std::string &mn = c.mnemonic;
        if (mn == "CM") {
            if (has_ce)
                deck_error("CM appears after the CE that closed the comment block; a deck's "
                           "comment cards are its first cards, and the printout echoes them as "
                           "one block");
            comments.push_back(utf8(c.text()));
            return;
        }
        if (mn == "CE") {
            if (has_ce) deck_error("CE appears twice; one CE closes a comment block");
            has_ce = true;
            ce_text = utf8(c.text());
            return;
        }
        if (!has_ce)
            deck_error(mn + " arrives before any CE card; a deck's comment block must be closed "
                            "by CE before its first data card");
        if (mn == "SP") deck_error(sp_is_sphere(c) ? kSpSphere : kSpPatch);
        auto refused = refused_by_name().find(mn);
        if (refused != refused_by_name().end()) deck_error(refused->second);
        bool known = false;
        for (const char *v : kVocabulary) known = known || mn == v;
        if (!known)
            deck_error(mn + " is not a card in this engine's nec5 dialect, whose vocabulary is "
                            "the fifteen mnemonics EZNEC emits (GW, GE, GN, GD, EX, LD, TL, NT, "
                            "FR, PQ, RP, XQ, NE, NH, EN), the six 4nec2's NEC-5 package adds "
                            "(GA, GH, GM, GX, GS, PT) and CW");
        int minimum = min_fields(mn);
        if (minimum >= 0 && c.values.size() < static_cast<std::size_t>(minimum)) {
            std::size_t written = c.values.size();
            deck_error(mn + " carries " + std::to_string(written) + " " +
                       (written == 1 ? "field" : "fields") + " and needs at least " +
                       std::to_string(minimum));
        }
        if (mn == "GW") {
            const std::string why = gw_field_refusal(c);
            if (!why.empty()) deck_error(why);
        }
        // `_Nec5Parser._geometry_tl`: before GE, TL is the connection-tolerance card
        if (mn == "TL" && !has_ge) return geometry_tl(c);
        // `_ECHOED_INTEGERS`: the fields the printout echoes as integers,
        // read here first so a NaN or an infinity refuses by card and field
        const bool geometry = mn == "GW" || mn == "GA" || mn == "GH" || mn == "CW" ||
                              mn == "GM" || mn == "GX" || mn == "GS";
        if (geometry) {
            c.i(0);
            c.i(1);
            if (mn == "CW") c.i(9);
            if (mn == "GM") c.i(8);
        } else if (has_ge) {
            for (std::size_t k = 0; k < 4; k++) c.i(k);
        }
        if (geometry) {
            const std::size_t n_before = wires.size();
            if (mn == "GW") gw(c);
            if (mn == "GA") ga(c);
            if (mn == "GH") gh(c);
            if (mn == "CW") cw(c);
            if (mn == "GM") gm(c);
            if (mn == "GX") gx(c);
            if (mn == "GS") gs(c);
            // every wire the card built or moved (`wire_geometry_refusal`,
            // `_nec2_geometry._appends_only`, momwire#1929): a card that only
            // appends left the earlier wires as the card before it passed them
            const bool appends = mn == "GW" || mn == "GA" || mn == "GH" || mn == "CW" ||
                                 mn == "GX" || (mn == "GM" && !c.i(1).is_zero());
            for (std::size_t k = appends ? n_before : 0; k < wires.size(); k++) {
                const Wire &w = wires[k];
                bool finite = true, far = false;
                wire_geometry_scan(w.end1, 3, finite, far);
                wire_geometry_scan(w.end2, 3, finite, far);
                for (const auto &q : w.path) wire_geometry_scan(q.data(), 3, finite, far);
                if (!std::isfinite(w.radius)) finite = false;
                const std::string why = wire_geometry_refusal(mn, w.tag, finite, far);
                if (!why.empty()) deck_error(why);
            }
            return;
        }
        if (mn == "PT") return pt_card(c);
        if (mn == "GE") return ge(c);
        if (mn == "GN") return gn(c);
        if (mn == "GD") return gd(c);
        if (mn == "EX") return ex(c);
        if (mn == "LD") return ld(c);
        if (mn == "TL") return tl(c);
        if (mn == "NT") return nt(c);
        if (mn == "FR") return fr(c);
        if (mn == "RP") return rp(c);
        if (mn == "NE" || mn == "NH") return ne(c);
        if (mn == "PQ") {
            pq = c.i(0);
            has_pq = true;
            return;
        }
        // XQ, the vocabulary's remainder (EN never reaches here)
        Request r;
        r.kind = Request::execute;
        r.flag = c.i(0);
        requests.push_back(r);
    }

    // -- the deck --

    // `_nec5._element_length`
    static double element_length(const Wire &w, int end) {
        if (!w.path.empty()) {
            const Point3 &a = end == 0 ? w.path[0] : w.path[w.path.size() - 2];
            const Point3 &b = end == 0 ? w.path[1] : w.path.back();
            return dist3(a.data(), b.data());
        }
        return dist3(w.end1, w.end2) / to_double(w.segment_count);
    }

    // `_nec5._joined`: every end NEC-5 joins to an earlier end, moved onto it.
    static std::vector<Wire> joined(const std::vector<Wire> &in, double kJoinFraction) {
        std::vector<std::pair<Point3, double>> nodes;
        std::vector<Wire> out;
        out.reserve(in.size());
        for (const Wire &w : in) {
            Point3 ends[2] = {Point3{w.end1[0], w.end1[1], w.end1[2]},
                              Point3{w.end2[0], w.end2[1], w.end2[2]}};
            for (int k = 0; k < 2; ++k) {
                const Point3 point = ends[k];
                const Point3 *target = nullptr;
                for (const auto &node : nodes)
                    if (dist3(point.data(), node.first.data()) < node.second) {
                        target = &node.first;
                        break;
                    }
                if (target) {
                    ends[k] = *target;
                } else if (k == 1 &&
                           dist3(point.data(), ends[0].data()) < kJoinFraction * element_length(w, 0)) {
                    ends[k] = ends[0];
                } else {
                    nodes.emplace_back(point, kJoinFraction * element_length(w, k));
                }
            }
            // `(ends[0], ends[1]) != (wire.end1, wire.end2)`: float ==, so a
            // join onto 0.0 from -0.0 leaves the wire as it was.
            bool changed = false;
            for (int d = 0; d < 3; ++d)
                changed = changed || ends[0][d] != w.end1[d] || ends[1][d] != w.end2[d];
            if (!changed) {
                out.push_back(w);
                continue;
            }
            Wire j = w;
            for (int d = 0; d < 3; ++d) {
                j.end1[d] = ends[0][d];
                j.end2[d] = ends[1][d];
            }
            if (!j.path.empty()) {
                j.path.front() = ends[0];
                j.path.back() = ends[1];
            }
            out.push_back(j);
        }
        return out;
    }

    // `_nec5._Nec5Parser._symmetry`
    bool symmetry(Symmetry &out) const {
        if (!has_gx) return false;
        long long planes = ((gx_code / 100) % 10 ? 1 : 0) + ((gx_code / 10) % 10 ? 1 : 0);
        if (gx_code % 10) {
            if (!ge_flag.is_zero())
                deck_error("GX reflects the structure in the Z = 0 plane over a ground (GE " +
                           S(ge_flag) +
                           "); the copy lands below the ground plane, which this engine's nec5 "
                           "dialect does not serve as a reflection - write the buried wires as GW "
                           "cards");
            planes += 1;
        }
        const long long sections = 1LL << planes;
        if (sections == 1) return false;
        out.sections = sections;
        out.block_wires = gx_block;
        return true;
    }

    Deck deck(const std::string &latin1_source) const {
        if (!has_ge)
            deck_error("deck has no GE card; GE closes the geometry section and carries the "
                       "ground flag, and EZNEC writes one on every deck");
        const std::string why = repeated_tag_refusal();
        if (!why.empty()) deck_error(why);
        Deck d;
        d.comments = comments;
        d.ce_text = ce_text;
        d.source_text = utf8(latin1_source);
        d.wires = joined(wires, join_fraction);
        d.geometry_cards = geometry_cards;
        d.has_symmetry = symmetry(d.symmetry);
        d.geometry_too_large = geometry_too_large;
        d.ge_flag = ge_flag;
        d.ge_second = ge_second;
        d.geometry_file = geometry_file;
        d.ground = ground;
        d.sources = sources;
        d.loads = loads;
        d.conductivities = conductivities;
        d.load_cards = load_cards;
        for (const Conductivity &c : conductivities) {
            std::vector<Int> tags = c.tag.is_zero()
                                        ? wires_in_absolute_range(c.segment_from, c.segment_thru)
                                        : std::vector<Int>{c.tag};
            for (const Int &t : tags) set_entry(d.wire_conductivity, t, c.sigma);
        }
        d.distributed_rlc = distributed_rlc;
        for (const DistributedRLCCard &c : distributed_rlc) {
            std::vector<Int> tags = c.tag.is_zero()
                                        ? wires_in_absolute_range(c.segment_from, c.segment_thru)
                                        : std::vector<Int>{c.tag};
            for (const Int &t : tags) set_entry(d.wire_distributed_rlc, t, c.spec);
        }
        d.transmission_lines = lines;
        d.networks = networks;
        d.has_frequency = has_frequency;
        d.frequency_mhz = frequency_mhz;
        d.frequencies_mhz = frequencies_mhz;
        d.frequencies_too_many = frequencies_too_many;
        d.requests = requests;
        d.has_pq = has_pq;
        d.pq = pq;
        d.has_pt = has_pt;
        d.pt = pt;
        return d;
    }

    template <class V>
    static void set_entry(std::vector<std::pair<Int, V>> &m, const Int &k, const V &v) {
        for (auto &e : m)
            if (e.first == k) {
                e.second = v;
                return;
            }
        m.emplace_back(k, v);
    }
};

DeckOutcome outcome_of(const ParseError &e) {
    DeckOutcome o;
    o.ok = false;
    o.kind = e.kind;
    o.message = e.what();
    return o;
}

}  // namespace

// `_catenary` (declared in the header)
std::vector<std::array<double, 3>> catenary_points(const Card &card, long long max_segments,
                                                   double *length) {
    Int n_seg = card.i(1);
    const double p1[3] = {card.f(2), card.f(3), card.f(4)};
    const double p2[3] = {card.f(5), card.f(6), card.f(7)};
    double radius = card.f(8), icat = card.f(9), rhm = card.f(10), zm = card.f(11);
    if (n_seg < Int(1)) deck_error("CW segment count must be >= 1, got " + n_seg.str());
    if (radius <= 0.0) deck_error("CW needs a positive wire radius (F7), got " + py_g(radius));
    if (!(icat == 1.0 || icat == 2.0 || icat == 3.0))
        deck_error("CW ICAT must be 1 (a point the wire passes through), 2 (the sag below the "
                   "straight line at a distance) or 3 (the wire's length), got " +
                   py_g(icat));
    double dx = p2[0] - p1[0], dy = p2[1] - p1[1], h = p2[2] - p1[2];
    double d = py_hypot2(dx, dy);
    if (d == 0.0)
        deck_error("CW's two ends are one above the other, so there is no horizontal span for the "
                   "wire to hang across");
    double ex = dx / d, ey = dy / d;
    if (!n_seg.fits_i64() || n_seg.i64() > max_segments) return {};
    long long n = n_seg.i64();
    double dn = static_cast<double>(n);
    std::vector<std::array<double, 3>> out;

    std::vector<double> signs;
    bool length_fixed = icat == 3.0;
    double drop = 0.0;
    if (length_fixed) {
        if (rhm <= py_hypot2(d, h)) {
            for (long long i = 0; i <= n; i++) {
                std::array<double, 3> v;
                for (int c = 0; c < 3; c++)
                    v[c] = p1[c] + (p2[c] - p1[c]) * static_cast<double>(i) / dn;
                out.push_back(v);
            }
            *length = dist3(p1, p2);
            return out;
        }
        signs.push_back(1.0);
    } else {
        if (rhm == 0.0 || rhm == d)
            deck_error("CW with RHM = " + py_g(rhm) +
                       " puts the point at an end of the wire, which fixes nothing about its shape");
        drop = icat == 2.0 ? zm : p1[2] + h * rhm / d - zm;
        if (drop == 0.0)
            deck_error("CW's point lies on the straight line between the ends, so no catenary "
                       "passes through it");
        bool inside = 0.0 < rhm && rhm < d;
        double sd = std::copysign(1.0, drop);
        if (inside) {
            signs.push_back(sd);
        } else {
            signs.push_back(-sd);
            signs.push_back(sd);
        }
    }
    auto gfun = [&](double k) {
        CwShape sh(k, d, h);
        if (length_fixed) return sh.s(d) - rhm;
        return h * rhm / d - sh.z(rhm) - drop;
    };
    double k = 0.0;
    if (!cw_solve_k(gfun, d, signs, k))
        deck_error("no catenary between CW's ends fits ICAT " + py_g(icat) + " with RHM = " + py_g(rhm) +
                   " and ZM = " + py_g(zm));
    CwShape sh(k, d, h);
    std::vector<double> us;
    if (k > 0.0) {
        double total = sh.s(d);
        us.push_back(0.0);
        for (long long i = 1; i < n; i++) {
            double target = total * static_cast<double>(i) / dn;
            us.push_back(cw_bisect([&](double u) { return sh.s(u) - target; }, 0.0, d));
        }
        us.push_back(d);
    } else {
        for (long long i = 0; i <= n; i++) us.push_back(d * static_cast<double>(i) / dn);
    }
    out.push_back({p1[0], p1[1], p1[2]});
    for (std::size_t i = 1; i + 1 < us.size(); i++) {
        double u = us[i];
        out.push_back({p1[0] + ex * u, p1[1] + ey * u, p1[2] + sh.z(u)});
    }
    out.push_back({p2[0], p2[1], p2[2]});
    *length = sh.s(d);
    return out;
}


const Wire *Deck::wire(const Int &tag) const {
    for (const Wire &w : wires)
        if (w.tag == tag) return &w;
    return nullptr;
}

// ============================================================================
// The entry points
// ============================================================================

Deck parse_nec5(const std::string &text) {
    Parser p;
    std::vector<std::string> ls = py_splitlines(text);
    p.feed_lines(ls, 0, ls.size());
    p.close();
    return p.deck(text);
}

std::vector<DeckOutcome> parse_nec5_shared(const std::vector<std::string> &texts) {
    std::vector<DeckOutcome> out;
    if (texts.empty()) return out;
    std::vector<std::vector<std::string>> split;
    for (const std::string &t : texts) split.push_back(py_splitlines(t));
    const std::vector<std::string> &first = split[0];
    std::size_t limit = first.size();
    for (const auto &ls : split) limit = std::min(limit, ls.size());
    std::size_t shared = 0;
    while (shared < limit) {
        bool same = true;
        for (const auto &ls : split) same = same && ls[shared] == first[shared];
        if (!same) break;
        ++shared;
    }
    Parser prefix;
    bool failed = false;
    DeckOutcome failure;
    try {
        prefix.feed_lines(first, 0, shared);
    } catch (const ParseError &e) {
        failed = true;
        failure = outcome_of(e);
    }
    for (std::size_t t = 0; t < texts.size(); ++t) {
        if (failed) {
            out.push_back(failure);
            continue;
        }
        try {
            Parser p = prefix;
            p.feed_lines(split[t], shared, split[t].size());
            p.close();
            DeckOutcome o;
            o.ok = true;
            o.deck = p.deck(texts[t]);
            out.push_back(std::move(o));
        } catch (const ParseError &e) {
            out.push_back(outcome_of(e));
        }
    }
    return out;
}

std::string Structure::deck_text() const { return has_terminator ? body + "EN\n" : body; }

std::string Structure::echo_text() const {
    return has_terminator ? body + terminator + "\n" : body;
}

namespace {

// `_mnemonic(line)`: the first two letters of the first token, upper-cased.
std::string sniff_mnemonic(const std::string &line) {
    std::vector<std::string> tokens = py_split(replace_char(py_strip(line), ',', ' '));
    return tokens.empty() ? std::string() : py_upper(head(tokens[0], 2));
}

}  // namespace

bool Structure::ends_on_nx() const { return has_terminator && sniff_mnemonic(terminator) == "NX"; }

bool split_structures(const std::string &text, std::vector<Structure> &structures, bool open_end) {
    structures.clear();
    std::string body;
    bool broke = false;
    for (const std::string &line : py_splitlines(text)) {
        std::string mn = sniff_mnemonic(line);
        if (mn == "NX" || mn == "EN") {
            Structure s;
            s.body = body;
            s.has_terminator = true;
            s.terminator = py_strip(line);
            structures.push_back(s);
            body.clear();
            if (mn == "EN") {
                broke = true;
                break;
            }
        } else {
            body += line + "\n";
        }
    }
    if (!broke) {
        if (!body.empty() ||
            (!open_end && !structures.empty() && structures.back().has_terminator)) {
            Structure s;
            s.body = body;
            structures.push_back(s);
        }
    }
    bool any_nx = false;
    for (const Structure &s : structures) any_nx = any_nx || s.ends_on_nx();
    if (!any_nx) {
        structures.clear();
        return false;
    }
    return true;
}

bool next_structure(const std::string &text, bool final, std::size_t &end, bool &is_en) {
    // `text.splitlines(keepends=True)`, one line at a time
    std::size_t k = 0, start = 0;
    while (start < text.size()) {
        bool broken = false;
        while (k < text.size()) {
            const uc c = static_cast<uc>(text[k]);
            if (py_linebreak(c)) {
                if (c == '\r' && k + 1 < text.size() && text[k + 1] == '\n') ++k;
                ++k;
                broken = true;
                break;
            }
            ++k;
        }
        if (!broken && !final) return false;
        const std::string mn = sniff_mnemonic(text.substr(start, k - start));
        if (mn == "NX" || mn == "EN") {
            end = k;
            is_en = mn == "EN";
            return true;
        }
        start = k;
    }
    return false;
}

bool split_runs(const std::string &text, std::vector<std::string> &out) {
    out.clear();
    static const char *const run_cards[] = {"EX", "RP", "NE", "NH", "PQ", "XQ"};
    auto is_run_card = [](const std::string &c) {
        for (const char *r : run_cards)
            if (c == r) return true;
        return false;
    };
    auto card_of = [](const std::string &ln) { return py_upper(head(ln, 2)); };
    std::vector<std::string> lines = py_splitlines(text);
    std::size_t ge = lines.size();
    for (std::size_t k = 0; k < lines.size(); ++k)
        if (card_of(lines[k]) == "GE") {
            ge = k;
            break;
        }
    if (ge == lines.size()) return false;
    std::vector<std::vector<std::string>> blocks(1);
    for (std::size_t k = ge + 1; k < lines.size(); ++k) {
        const std::string &ln = lines[k];
        std::string card = card_of(ln);
        if (py_strip(ln).empty() || card == "EN") continue;
        blocks.back().push_back(ln);
        if (card == "XQ") blocks.emplace_back();
    }
    std::vector<std::vector<std::string>> kept;
    for (auto &b : blocks)
        if (!b.empty()) kept.push_back(b);
    std::size_t closed = 0;
    for (const auto &b : kept)
        if (card_of(b.back()) == "XQ") ++closed;
    if (closed <= 1) return false;
    for (std::size_t r = 1; r < kept.size(); ++r)
        for (const std::string &ln : kept[r]) {
            std::string card = card_of(ln);
            // a later run may also carry PT (`_serve._LATER_RUN_CARDS`, momwire#1696)
            if (!is_run_card(card) && card != "PT")
                throw ParseError(
                    ErrorKind::serve_refusal,
                    "XQ block " + std::to_string(r + 1) + " carries " + card +
                        ": a multi-run deck is served when its later runs change only their "
                        "sources and requests (EX, RP, NE, NH, PQ, PT), which is what SimNEC writes. "
                        "Every run reuses the first block's structure, ground, loads and "
                        "frequency, so a block that changes one of those is refused rather than "
                        "silently ignored");
        }
    std::vector<std::string> common;
    for (const std::string &ln : kept[0])
        if (!is_run_card(card_of(ln))) common.push_back(ln);
    // a later run's PT holds until another replaces it; the first run's stays
    // among the common cards (`_serve.split_runs`, momwire#1696)
    std::string pt;
    bool have_pt = false;
    for (std::size_t r = 0; r < kept.size(); ++r) {
        const auto &block = kept[r];
        if (r)
            for (const std::string &ln : block)
                if (card_of(ln) == "PT") {
                    pt = ln;
                    have_pt = true;
                }
        std::vector<std::string> parts(lines.begin(), lines.begin() + ge + 1);
        parts.insert(parts.end(), common.begin(), common.end());
        if (have_pt) parts.push_back(pt);
        std::string xq;
        bool has_xq = false;
        for (const std::string &ln : block) {
            std::string card = card_of(ln);
            if (is_run_card(card) && card != "XQ") parts.push_back(ln);
        }
        for (const std::string &ln : block)
            if (card_of(ln) == "XQ") {
                xq = ln;
                has_xq = true;
                break;
            }
        parts.push_back(has_xq ? xq : std::string("XQ 0"));
        parts.push_back("EN");
        std::string joined;
        for (std::size_t k = 0; k < parts.size(); ++k) {
            if (k) joined += "\n";
            joined += parts[k];
        }
        out.push_back(joined + "\n");
    }
    return true;
}

// `_shell._stepping_refusal`: why a stepping-FR deck is not served, or ""
// when it is (momwire#1508). `deck_text` is the deck's source text (the echo
// when one was given), latin-1.
std::string stepping_refusal(const std::string &deck_text, bool multi_run) {
    if (multi_run)
        return "a stepping FR is served in a deck with one run; this deck has several "
               "XQ blocks, and the licensed NEC-5 answers every block after the first at "
               "the sweep's last frequency only, which this engine does not reproduce. "
               "Give each run its own deck, or step one frequency per run";
    // `_printout.post_ge_cards`: every card after GE, through EN.
    std::vector<std::string> cards;
    bool seen_ge = false;
    for (const std::string &line : latin1_splitlines(deck_text)) {
        Card card;
        if (!read_card(line, card)) continue;
        if (!seen_ge) {
            seen_ge = card.mnemonic == "GE";
            continue;
        }
        cards.push_back(card.mnemonic);
        if (card.mnemonic == "EN") break;
    }
    std::size_t first = cards.size();
    for (std::size_t k = 0; k < cards.size(); ++k)
        if (cards[k] == "RP" || cards[k] == "XQ") {
            first = k;
            break;
        }
    if (first == cards.size())
        return "a stepping FR needs an XQ or RP after it to run the sweep; without one "
               "the licensed NEC-5 solves no frequency at all (a near-field request "
               "alone does not start the loop), so add XQ after the last request";
    for (std::size_t k = first + 1; k < cards.size(); ++k)
        if (cards[k] != "XQ" && cards[k] != "EN" && cards[k] != "NX")
            return cards[k] +
                   " follows the card that runs the stepping FR's sweep; the licensed "
                   "NEC-5 answers it at the sweep's last frequency only, which this engine "
                   "does not reproduce. Put every request before the first RP or XQ";
    return "";
}

// `_serve.split_sequence`'s reading, up to the solve: 1 when the deck is
// read as a program (a later run carries an FR, the first run steps and
// another follows, or a later run is requests alone), 0 when not, -1 with `why` when a later run changes a
// structural card (`_printout.execution_groups` for the runs).
int sequence_read(const std::string &deck_text, std::string &why, std::vector<Card> *cards_out,
                  std::vector<std::vector<std::size_t>> *groups_out,
                  std::vector<std::size_t> *tail_out) {
    std::vector<Card> cards;
    bool seen_ge = false;
    for (const std::string &line : latin1_splitlines(deck_text)) {
        Card card;
        if (!read_card(line, card)) continue;
        if (!seen_ge) {
            seen_ge = card.mnemonic == "GE";
            continue;
        }
        cards.push_back(card);
        if (card.mnemonic == "EN") break;
    }
    std::vector<std::vector<std::size_t>> groups;
    std::vector<std::size_t> pending;
    bool changed = true;
    for (std::size_t k = 0; k < cards.size(); ++k) {
        const std::string &m = cards[k].mnemonic;
        if (m == "EN" || m == "NX") break;
        pending.push_back(k);
        const bool request = m == "NE" || m == "NH";
        if (m == "RP" || (m == "XQ" && changed) || (request && !changed && !groups.empty())) {
            groups.push_back(pending);
            pending.clear();
            changed = false;
        } else if (m != "XQ" && !request) {
            changed = true;
        }
    }
    if (groups.size() < 2) return 0;
    bool first_steps = false, later_fr = false, requests_alone = false;
    for (std::size_t g = 1; g < groups.size(); ++g) {
        bool alone = true;
        for (std::size_t k : groups[g]) {
            const std::string &m = cards[k].mnemonic;
            alone = alone && (m == "RP" || m == "NE" || m == "NH" || m == "XQ");
        }
        requests_alone = requests_alone || alone;  // one XQ or several (NEC-5's order)
    }
    for (std::size_t k : groups[0])
        if (cards[k].mnemonic == "FR" && Int(1) < cards[k].i(1)) first_steps = true;
    for (std::size_t g = 1; g < groups.size(); ++g)
        for (std::size_t k : groups[g])
            if (cards[k].mnemonic == "FR") later_fr = true;
    if (!first_steps && !later_fr && !requests_alone) return 0;
    // a later run may also carry PT (`_serve._LATER_SEQUENCE_CARDS`, momwire#1696)
    static const char *kSeq[] = {"EX", "RP", "NE", "NH", "PQ", "XQ", "FR", "PT"};
    for (std::size_t g = 1; g < groups.size(); ++g)
        for (std::size_t k : groups[g]) {
            bool ok = false;
            for (const char *c : kSeq) ok = ok || cards[k].mnemonic == c;
            if (!ok) {
                why = "run " + std::to_string(g + 1) + " carries " + cards[k].mnemonic +
                      ": a deck whose later runs change their frequency, sources and requests "
                      "(FR, EX, RP, NE, NH, PQ, PT) is served, each run at the FR in force, as the "
                      "licensed NEC-5 reads it; every run reuses the first run's structure, "
                      "ground and loads, so a run that changes one of those is refused rather "
                      "than silently ignored";
                return -1;
            }
        }
    if (cards_out) *cards_out = std::move(cards);
    if (groups_out) *groups_out = std::move(groups);
    if (tail_out) *tail_out = std::move(pending);
    return 1;
}

// `split_sequence`'s run decks (momwire#1602): the deck through GE, the
// first run's structural cards, the FR in force, the sources in force (the
// latest run that wrote EX) and the run's own requests, then XQ and EN.
bool sequence_texts(const std::string &deck_text, const std::vector<Card> &cards,
                    const std::vector<std::vector<std::size_t>> &groups,
                    std::vector<std::string> &texts, std::vector<bool> &full,
                    std::vector<bool> &sources) {
    static const char *kSeq[] = {"EX", "RP", "NE", "NH", "PQ", "XQ", "FR"};
    auto in_seq = [](const std::string &m) {
        for (const char *c : kSeq)
            if (m == c) return true;
        return false;
    };
    const std::vector<std::string> lines = latin1_splitlines(deck_text);
    std::size_t ge = lines.size();
    for (std::size_t i = 0; i < lines.size(); ++i)
        if (py_upper(head(lines[i], 2)) == "GE") {
            ge = i;
            break;
        }
    if (ge == lines.size()) return false;  // `next(...)` finds nothing: Python's escape
    std::vector<std::string> common;
    for (std::size_t k : groups[0])
        if (!in_seq(cards[k].mnemonic)) common.push_back(cards[k].raw);
    bool have_fr = false, have_pt = false;
    std::string fr, pt;
    std::vector<std::string> in_force;
    for (std::size_t g = 0; g < groups.size(); ++g) {
        const std::vector<std::size_t> &group = groups[g];
        std::vector<std::string> exs, requests;
        bool group_fr = false;
        for (std::size_t k : group) {
            const std::string &m = cards[k].mnemonic;
            if (m == "PT" && g) {
                // a later run's PT holds until another replaces it; the first
                // run's stays among the common cards (momwire#1696)
                pt = cards[k].raw;
                have_pt = true;
            } else if (m == "FR") {
                fr = cards[k].raw;
                have_fr = group_fr = true;
            } else if (m == "EX") {
                exs.push_back(cards[k].raw);
            } else if (m == "RP" || m == "NE" || m == "NH" || m == "PQ") {
                requests.push_back(cards[k].raw);
            }
        }
        if (!exs.empty()) in_force = exs;
        std::string t;
        auto put = [&t](const std::string &line) {
            if (!t.empty()) t += "\n";
            t += line;
        };
        for (std::size_t i = 0; i <= ge; ++i) put(lines[i]);
        for (const std::string &line : common) put(line);
        if (have_pt) put(pt);
        if (have_fr) put(fr);
        for (const std::string &line : in_force) put(line);
        for (const std::string &line : requests) put(line);
        put("XQ");
        put("EN");
        texts.push_back(t + "\n");
        full.push_back(texts.size() == 1 || group_fr);
        sources.push_back(!exs.empty());
    }
    return true;
}

Answer answer(const std::string &text, const std::string *echo_text) {
    Answer a;
    std::vector<std::string> runs;
    bool has_runs = false;
    bool split_failed = false;
    ParseError split_failure(ErrorKind::serve_refusal, "");
    try {
        has_runs = split_runs(text, runs);
    } catch (const ParseError &e) {
        split_failed = true;
        split_failure = e;
    }
    std::vector<std::string> texts{text};
    if (has_runs) texts.insert(texts.end(), runs.begin(), runs.end());
    std::vector<DeckOutcome> parsed = parse_nec5_shared(texts);
    auto stop = [&a](ErrorKind kind, const std::string &message, bool refusal) {
        a.kind = refusal ? Answer::refused : Answer::raised;
        a.error_kind = kind;
        a.message = message;
        return a;
    };
    if (!parsed[0].ok)
        return stop(parsed[0].kind, parsed[0].message, parsed[0].kind == ErrorKind::deck_error);
    Deck deck = std::move(parsed[0].deck);
    if (echo_text) deck.source_text = utf8(*echo_text);
    {
        // `_answer`'s sequence reading (momwire 0.79.2), before the split
        std::string why;
        std::vector<Card> cards;
        std::vector<std::vector<std::size_t>> groups;
        std::vector<std::size_t> tail;
        const int seq = sequence_read(text, why, &cards, &groups, &tail);
        if (seq < 0) return stop(ErrorKind::serve_refusal, why, true);
        if (seq > 0) {
            std::vector<std::string> texts;
            std::vector<bool> full, sources;
            if (!sequence_texts(text, cards, groups, texts, full, sources)) {
                // no line starts GE (`next(...)` raises): left to Python
                a.kind = Answer::sequence;
                a.deck = std::move(deck);
                return a;
            }
            std::vector<DeckOutcome> runs = parse_nec5_shared(texts);
            for (std::size_t g = 0; g < groups.size(); ++g) {
                SequenceGroup sg;
                sg.parsed = std::move(runs[g]);
                sg.cards = std::move(groups[g]);
                sg.full = full[g];
                sg.sources = sources[g];
                a.groups.push_back(std::move(sg));
            }
            a.sequence_tail = std::move(tail);
            a.kind = Answer::sequence;
            a.deck = std::move(deck);
            return a;
        }
    }
    if (split_failed)
        return stop(split_failure.kind, split_failure.what(),
                    split_failure.kind == ErrorKind::serve_refusal);
    if (!deck.frequencies_mhz.empty()) {
        // `_answer`'s stepping branch (momwire#1508).
        const std::string why = stepping_refusal(echo_text ? *echo_text : text, has_runs);
        if (!why.empty()) return stop(ErrorKind::serve_refusal, why, true);
        a.kind = Answer::stepped;
        a.multi_run = has_runs;
        a.deck = std::move(deck);
        return a;
    }
    if (has_runs) {
        for (std::size_t k = 1; k < parsed.size(); ++k) {
            if (!parsed[k].ok)
                return stop(parsed[k].kind, parsed[k].message,
                            parsed[k].kind == ErrorKind::deck_error ||
                                parsed[k].kind == ErrorKind::serve_refusal);
            a.runs.push_back(std::move(parsed[k].deck));
        }
        a.kind = Answer::multi;
        a.deck = std::move(deck);
        return a;
    }
    a.kind = Answer::single;
    a.deck = std::move(deck);
    return a;
}

StreamRead read_stream(const std::string &text, bool open_end) {
    StreamRead s;
    s.chained = split_structures(text, s.structures, open_end);
    if (!s.chained) {
        s.answers.push_back(answer(text, nullptr));
        return s;
    }
    for (const Structure &st : s.structures) {
        std::string body = st.deck_text(), echo = st.echo_text();
        s.answers.push_back(answer(body, &echo));
        Answer::Kind k = s.answers.back().kind;
        if (k == Answer::refused || k == Answer::raised) break;
    }
    return s;
}

// ============================================================================
// The comparison format (mirrors `scripts/core_split/deck_compare.py`)
// ============================================================================

namespace {

struct Out {
    std::string s;
    void typ(const std::string &path, const std::string &name) { s += path + " : " + name + "\n"; }
    void seq(const std::string &path, const char *kind, std::size_t n) {
        s += path + " : " + kind + " " + std::to_string(n) + "\n";
    }
    void i(const std::string &path, const Int &v) { s += path + " = int " + v.str() + "\n"; }
    void f(const std::string &path, double v) { s += path + " = float " + hex_bits(v) + "\n"; }
    void c(const std::string &path, double re, double im) {
        s += path + " = complex " + hex_bits(re) + " " + hex_bits(im) + "\n";
    }
    void b(const std::string &path, bool v) {
        s += path + " = bool " + (v ? "True" : "False") + "\n";
    }
    void str(const std::string &path, const std::string &utf8_value) {
        s += path + " = str " + hex_bytes(utf8_value) + "\n";
    }
    void none(const std::string &path) { s += path + " = None\n"; }
    void f3(const std::string &path, const double *v, int n) {
        seq(path, "tuple", n);
        for (int k = 0; k < n; ++k) f(path + "[" + std::to_string(k) + "]", v[k]);
    }
    void error(const std::string &path, ErrorKind kind, const std::string &message) {
        s += path + " ! " + error_kind_name(kind) + " " + hex_bytes(message) + "\n";
    }
};

std::string idx(const std::string &path, std::size_t k) {
    return path + "[" + std::to_string(k) + "]";
}

void dump_node(Out &o, const std::string &p, const Node &n) {
    o.typ(p, "Nec5Node");
    o.i(p + ".tag", n.tag);
    o.i(p + ".node", n.node);
}

void dump_rlc(Out &o, const std::string &p, const DistributedRLC &r) {
    o.typ(p, "DistributedRLC");
    o.str(p + ".kind", r.kind);
    o.f(p + ".r", r.r);
    o.f(p + ".l", r.l);
    o.f(p + ".c", r.c);
    o.f(p + ".skin", r.skin);
}

void dump_load(Out &o, const std::string &p, const Load &l) {
    o.typ(p, "Nec5Load");
    dump_node(o, p + ".at", l.at);
    o.typ(p + ".spec", "LoadSpec");
    o.str(p + ".spec.kind", l.spec.kind);
    o.f(p + ".spec.r", l.spec.r);
    o.f(p + ".spec.l", l.spec.l);
    o.f(p + ".spec.c", l.spec.c);
    o.f(p + ".spec.x", l.spec.x);
    o.i(p + ".end_code", l.end_code);
    o.i(p + ".printed_location", l.printed_location);
}

void dump_cond(Out &o, const std::string &p, const Conductivity &c) {
    o.typ(p, "Nec5Conductivity");
    o.i(p + ".tag", c.tag);
    o.i(p + ".segment_from", c.segment_from);
    o.i(p + ".segment_thru", c.segment_thru);
    o.f(p + ".sigma", c.sigma);
}

void dump_drlc(Out &o, const std::string &p, const DistributedRLCCard &c) {
    o.typ(p, "Nec5DistributedRLC");
    o.i(p + ".tag", c.tag);
    o.i(p + ".segment_from", c.segment_from);
    o.i(p + ".segment_thru", c.segment_thru);
    dump_rlc(o, p + ".spec", c.spec);
}

void dump_deck_into(Out &o, const Deck &d, const std::string &p) {
    o.typ(p, "Nec5Deck");
    o.seq(p + ".comments", "tuple", d.comments.size());
    for (std::size_t k = 0; k < d.comments.size(); ++k) o.str(idx(p + ".comments", k), d.comments[k]);
    o.str(p + ".ce_text", d.ce_text);
    o.str(p + ".source_text", d.source_text);
    o.seq(p + ".wires", "tuple", d.wires.size());
    for (std::size_t k = 0; k < d.wires.size(); ++k) {
        std::string q = idx(p + ".wires", k);
        const Wire &w = d.wires[k];
        o.typ(q, "Nec5Wire");
        o.i(q + ".tag", w.tag);
        o.i(q + ".segment_count", w.segment_count);
        o.f3(q + ".end1", w.end1, 3);
        o.f3(q + ".end2", w.end2, 3);
        o.f(q + ".radius", w.radius);
        o.seq(q + ".path", "tuple", w.path.size());
        for (std::size_t n = 0; n < w.path.size(); ++n) o.f3(idx(q + ".path", n), w.path[n].data(), 3);
    }
    o.seq(p + ".geometry_cards", "tuple", d.geometry_cards.size());
    for (std::size_t k = 0; k < d.geometry_cards.size(); ++k) {
        std::string q = idx(p + ".geometry_cards", k);
        const Card &c = d.geometry_cards[k];
        o.typ(q, "Card");
        o.str(q + ".mnemonic", c.mnemonic);
        o.seq(q + ".values", "tuple", c.values.size());
        for (std::size_t n = 0; n < c.values.size(); ++n) o.f(idx(q + ".values", n), c.values[n]);
        o.str(q + ".raw", latin1_to_utf8(c.raw));
        if (c.has_trailer) o.str(q + ".trailer", latin1_to_utf8(c.trailer));
        else o.none(q + ".trailer");
    }
    if (d.has_symmetry) {
        o.typ(p + ".symmetry", "Nec5Symmetry");
        o.i(p + ".symmetry.sections", Int(d.symmetry.sections));
        o.i(p + ".symmetry.block_wires", Int(static_cast<long long>(d.symmetry.block_wires)));
    } else {
        o.none(p + ".symmetry");
    }
    o.i(p + ".ge_flag", d.ge_flag);
    o.i(p + ".ge_second", d.ge_second);
    o.b(p + ".geometry_file", d.geometry_file);
    {
        std::string q = p + ".ground";
        const Ground &g = d.ground;
        switch (g.kind) {
        case Ground::free_space: o.typ(q, "Nec5FreeSpace"); break;
        case Ground::perfect: o.typ(q, "Nec5PerfectGround"); break;
        case Ground::sommerfeld:
            o.typ(q, "Nec5SommerfeldGround");
            o.f(q + ".eps_r", g.eps_r);
            o.f(q + ".sigma", g.sigma);
            o.c(q + ".mu_r", g.mu_re, g.mu_im);
            o.i(q + ".spelling", g.spelling);
            break;
        case Ground::mininec:
            o.typ(q, "Nec5MininecGround");
            o.i(q + ".ix", g.ix);
            o.f(q + ".eps_r", g.eps_r);
            o.f(q + ".sigma", g.sigma);
            o.c(q + ".mu_r", g.mu_re, g.mu_im);
            o.b(q + ".sigma_sets_im_epsc", g.sigma_sets_im_epsc);
            break;
        }
    }
    o.seq(p + ".sources", "tuple", d.sources.size());
    for (std::size_t k = 0; k < d.sources.size(); ++k) {
        std::string q = idx(p + ".sources", k);
        const Source &s = d.sources[k];
        o.typ(q, "Nec5Source");
        o.i(q + ".kind", s.kind);
        dump_node(o, q + ".at", s.at);
        o.c(q + ".drive", s.drive_re, s.drive_im);
        o.i(q + ".end_code", s.end_code);
        o.i(q + ".printed_location", s.printed_location);
    }
    o.seq(p + ".loads", "tuple", d.loads.size());
    for (std::size_t k = 0; k < d.loads.size(); ++k) dump_load(o, idx(p + ".loads", k), d.loads[k]);
    o.seq(p + ".conductivities", "tuple", d.conductivities.size());
    for (std::size_t k = 0; k < d.conductivities.size(); ++k)
        dump_cond(o, idx(p + ".conductivities", k), d.conductivities[k]);
    o.seq(p + ".load_cards", "tuple", d.load_cards.size());
    for (std::size_t k = 0; k < d.load_cards.size(); ++k) {
        std::string q = idx(p + ".load_cards", k);
        const LoadCardRef &r = d.load_cards[k];
        if (r.kind == LoadCardRef::load) dump_load(o, q, d.loads[r.index]);
        else if (r.kind == LoadCardRef::conductivity) dump_cond(o, q, d.conductivities[r.index]);
        else dump_drlc(o, q, d.distributed_rlc[r.index]);
    }
    o.seq(p + ".wire_conductivity", "mapping", d.wire_conductivity.size());
    for (std::size_t k = 0; k < d.wire_conductivity.size(); ++k) {
        std::string q = p + ".wire_conductivity{" + std::to_string(k) + "}";
        o.i(q + ".key", d.wire_conductivity[k].first);
        o.f(q + ".value", d.wire_conductivity[k].second);
    }
    o.seq(p + ".distributed_rlc", "tuple", d.distributed_rlc.size());
    for (std::size_t k = 0; k < d.distributed_rlc.size(); ++k)
        dump_drlc(o, idx(p + ".distributed_rlc", k), d.distributed_rlc[k]);
    o.seq(p + ".wire_distributed_rlc", "mapping", d.wire_distributed_rlc.size());
    for (std::size_t k = 0; k < d.wire_distributed_rlc.size(); ++k) {
        std::string q = p + ".wire_distributed_rlc{" + std::to_string(k) + "}";
        o.i(q + ".key", d.wire_distributed_rlc[k].first);
        dump_rlc(o, q + ".value", d.wire_distributed_rlc[k].second);
    }
    o.seq(p + ".transmission_lines", "tuple", d.transmission_lines.size());
    for (std::size_t k = 0; k < d.transmission_lines.size(); ++k) {
        std::string q = idx(p + ".transmission_lines", k);
        const TransmissionLine &t = d.transmission_lines[k];
        o.typ(q, "Nec5TransmissionLine");
        dump_node(o, q + ".end_a", t.end_a);
        dump_node(o, q + ".end_b", t.end_b);
        o.f(q + ".z0", t.z0);
        o.f(q + ".length_m", t.length_m);
        o.f3(q + ".shunt", t.shunt, 4);
    }
    o.seq(p + ".networks", "tuple", d.networks.size());
    for (std::size_t k = 0; k < d.networks.size(); ++k) {
        std::string q = idx(p + ".networks", k);
        const Network &n = d.networks[k];
        o.typ(q, "Nec5Network");
        dump_node(o, q + ".end_a", n.end_a);
        dump_node(o, q + ".end_b", n.end_b);
        o.c(q + ".y11", n.y11[0], n.y11[1]);
        o.c(q + ".y12", n.y12[0], n.y12[1]);
        o.c(q + ".y22", n.y22[0], n.y22[1]);
    }
    if (d.has_frequency) o.f(p + ".frequency_mhz", d.frequency_mhz);
    else o.none(p + ".frequency_mhz");
    o.seq(p + ".frequencies_mhz", "tuple", d.frequencies_mhz.size());
    for (std::size_t k = 0; k < d.frequencies_mhz.size(); ++k)
        o.f(idx(p + ".frequencies_mhz", k), d.frequencies_mhz[k]);
    o.seq(p + ".requests", "tuple", d.requests.size());
    for (std::size_t k = 0; k < d.requests.size(); ++k) {
        std::string q = idx(p + ".requests", k);
        const Request &r = d.requests[k];
        if (r.kind == Request::far_field) {
            o.typ(q, "Nec5FarFieldRequest");
            o.i(q + ".n_theta", r.n_theta);
            o.i(q + ".n_phi", r.n_phi);
            o.i(q + ".xnda", r.xnda);
            o.f(q + ".theta0_deg", r.theta0_deg);
            o.f(q + ".phi0_deg", r.phi0_deg);
            o.f(q + ".d_theta_deg", r.d_theta_deg);
            o.f(q + ".d_phi_deg", r.d_phi_deg);
            o.f(q + ".range_m", r.range_m);
            o.i(q + ".mode", r.mode);
            o.f(q + ".gnor_db", r.gnor_db);
        } else if (r.kind == Request::near_field) {
            o.typ(q, "Nec5NearFieldRequest");
            o.i(q + ".coordinates", r.coordinates);
            o.seq(q + ".counts", "tuple", 3);
            for (int c = 0; c < 3; ++c) o.i(idx(q + ".counts", c), r.counts[c]);
            o.f3(q + ".origin", r.origin, 3);
            o.f3(q + ".step", r.step, 3);
            o.b(q + ".magnetic", r.magnetic);
        } else {
            o.typ(q, "Nec5ExecuteRequest");
            o.i(q + ".flag", r.flag);
        }
    }
    if (d.has_pq) o.i(p + ".pq", d.pq);
    else o.none(p + ".pq");
    if (d.has_pt) o.i(p + ".pt", d.pt);
    else o.none(p + ".pt");
}

}  // namespace

std::string dump_deck(const Deck &deck, const std::string &path) {
    Out o;
    dump_deck_into(o, deck, path);
    return o.s;
}

std::string dump_parse(const std::string &text) {
    Out o;
    try {
        Deck d = parse_nec5(text);
        dump_deck_into(o, d, "parse");
    } catch (const ParseError &e) {
        o.error("parse", e.kind, e.what());
    }
    return o.s;
}

std::string dump_stream(const std::string &text) {
    Out o;
    StreamRead s = read_stream(text);
    if (!s.chained) {
        o.none("stream.structures");
    } else {
        o.seq("stream.structures", "list", s.structures.size());
        for (std::size_t k = 0; k < s.structures.size(); ++k) {
            std::string q = idx("stream.structures", k);
            o.str(q + ".body", utf8(s.structures[k].body));
            if (s.structures[k].has_terminator) o.str(q + ".terminator", utf8(s.structures[k].terminator));
            else o.none(q + ".terminator");
        }
    }
    o.seq("stream.answers", "list", s.answers.size());
    for (std::size_t k = 0; k < s.answers.size(); ++k) {
        std::string q = idx("stream.answers", k);
        const Answer &a = s.answers[k];
        switch (a.kind) {
        case Answer::refused: o.s += q + " = refused " + hex_bytes(a.message) + "\n"; break;
        case Answer::raised: o.error(q, a.error_kind, a.message); break;
        case Answer::single:
            o.s += q + " = single\n";
            dump_deck_into(o, a.deck, q + ".deck");
            break;
        case Answer::stepped:
            o.s += q + " = stepped\n";
            dump_deck_into(o, a.deck, q + ".deck");
            break;
        case Answer::sequence:
            o.s += q + " = sequence\n";
            dump_deck_into(o, a.deck, q + ".deck");
            break;
        case Answer::multi:
            o.s += q + " = multi\n";
            dump_deck_into(o, a.deck, q + ".deck");
            o.seq(q + ".runs", "list", a.runs.size());
            for (std::size_t r = 0; r < a.runs.size(); ++r)
                dump_deck_into(o, a.runs[r], idx(q + ".runs", r));
            break;
        }
    }
    return o.s;
}

std::string text_probe(const std::string &op, const std::string &arg) {
    Out o;
    auto list = [&o](const std::vector<std::string> &v) {
        o.seq("probe", "list", v.size());
        for (std::size_t k = 0; k < v.size(); ++k) o.str(idx("probe", k), utf8(v[k]));
    };
    if (op == "strip") {
        o.str("probe", utf8(py_strip(arg)));
    } else if (op == "split") {
        list(py_split(arg));
    } else if (op == "splitlines") {
        list(py_splitlines(arg));
    } else if (op == "upper") {
        std::size_t n = 0;
        std::string up = py_upper(arg, &n);
        o.str("probe", up);
        o.s += "probe.len = int " + std::to_string(n) + "\n";
    } else if (op == "isalpha" || op == "isdigit" || op == "isspace") {
        bool all = !arg.empty();
        for (char ch : arg) {
            uc c = static_cast<uc>(ch);
            all = all && (op == "isalpha" ? py_isalpha(c)
                          : op == "isdigit" ? py_isdigit(c)
                                            : py_isspace(c));
        }
        o.b("probe", all);
    } else if (op == "float" || op == "round" || op == "g" || op == "+g") {
        double v;
        if (!py_float(replace_char(replace_char(arg, 'D', 'E'), 'd', 'e'), v)) {
            o.none("probe");
        } else if (op == "float") {
            o.f("probe", v);
        } else if (op == "round") {
            if (std::isfinite(v)) o.i("probe", py_round(v));
            else o.s += "probe = nonfinite\n";
        } else {
            o.str("probe", py_g(v, op == "+g"));
        }
    } else if (op == "long_exponent_note") {
        const std::string note = long_exponent_note(long_exponent_tokens(arg));
        if (note.empty()) o.none("probe");
        else o.str("probe", note);
    } else if (op == "card") {
        Card c;
        try {
            if (!parse_card(arg, c)) {
                o.none("probe");
            } else {
                o.str("probe.mnemonic", c.mnemonic);
                o.seq("probe.values", "tuple", c.values.size());
                for (std::size_t k = 0; k < c.values.size(); ++k) o.f(idx("probe.values", k), c.values[k]);
                o.str("probe.raw", utf8(c.raw));
                if (c.has_trailer) o.str("probe.trailer", utf8(c.trailer));
                else o.none("probe.trailer");
            }
        } catch (const ParseError &e) {
            o.error("probe", e.kind, e.what());
        }
    } else {
        throw std::invalid_argument("unknown text probe " + op);
    }
    return o.s;
}

std::string format_g(double x) { return py_g(x); }

// --- the pieces the printout writer shares (`_nec5_razor_printout_core.cpp`)

double Card::f(std::size_t k) const { return k < values.size() ? values[k] : 0.0; }

// `Card.i`: an infinite / NaN field refuses the deck (a DeckError) where
// Python's does, in its words
Int Card::i(std::size_t k) const {
    double v = f(k);
    if (std::isnan(v))
        throw ParseError(ErrorKind::deck_error,
                         mnemonic + " field " + std::to_string(k + 1) +
                             " is NaN; an integer field must be a finite number");
    if (std::isinf(v))
        throw ParseError(ErrorKind::deck_error,
                         mnemonic + " field " + std::to_string(k + 1) +
                             " is infinite; an integer field must be a finite number");
    return py_round(v);
}

// `deck._cards.infinite_angle_refusal`
std::string infinite_angle_refusal(const std::string &mnemonic) {
    return mnemonic + " turns its fields into an infinite angle; a card's angles, turns and lengths must be finite numbers";
}

// `deck._cards.wire_geometry_refusal`, as a scan and a sentence: `scan`
// folds a point's coordinates into the two flags (a radius only ever
// clears `finite`, which its caller does).
void wire_geometry_scan(const double *p, std::size_t n, bool &finite, bool &far) {
    for (std::size_t k = 0; k < n; k++) {
        if (!std::isfinite(p[k]))
            finite = false;
        else if (std::fabs(p[k]) > kMaxCoordinate)
            far = true;
    }
}

std::string wire_geometry_refusal(const std::string &mnemonic, const Int &tag, bool finite,
                                  bool far) {
    if (!finite)
        return mnemonic + " leaves tag " + tag.str() +
               " with a coordinate or radius that is not a finite number; a wire's ends and "
               "radius must stay finite";
    if (far)
        return mnemonic + " puts tag " + tag.str() +
               " more than 1e+299 m from the origin; this engine meshes wires within 1e+299 m "
               "of it";
    return std::string();
}

// `deck._cards.ld_rlc_refusal`: a parallel RLC with every element zero has
// Y = 0 and no impedance; a series one is a short and reads on.
std::string ld_rlc_refusal(bool parallel, double r, double l, double c) {
    if (parallel && r == 0.0 && l == 0.0 && c == 0.0)
        return "LD 1 with R = L = C = 0 is a parallel load with every element zero, which "
               "has no defined impedance; this engine refuses it rather than read it as a "
               "short or an open";
    return std::string();
}

// `deck._cards.gw_field_refusal`: why a GW card is malformed past serving,
// or the empty string. Every dialect's reader asks it on the card, before
// anything else reads the card.
std::string gw_field_refusal(const Card &card) {
    for (std::size_t k = 0; k < 9 && k < card.values.size(); k++)
        if (!std::isfinite(card.values[k]))
            return "GW field " + std::to_string(k + 1) +
                   " is not a finite number; a wire's tag, segment count, end coordinates and "
                   "radius must all be finite";
    if (card.i(1) > Int(kMaxWireSegments))
        return "GW tag " + card.i(0).str() + " asks for more than " +
               std::to_string(kMaxWireSegments) + " segments; this engine meshes at most " +
               std::to_string(kMaxWireSegments) + " segments on one wire";
    return std::string();
}

double gh_spiral_length(const Card &card) {
    // `sum(math.dist(a, b) for a, b in zip(nodes[:-1], nodes[1:]))`: CPython's
    // float sum from the int 0 (Neumaier), over `math.dist`'s chords
    const std::vector<Point3> v = helix_points(card, card.i(1).i64());
    double f = 0.0, c = 0.0;
    for (std::size_t k = 0; k + 1 < v.size(); k++) {
        const double x = dist3(v[k].data(), v[k + 1].data());
        if (k == 0) {
            f = 0.0 + x;
            continue;
        }
        const double t = f + x;
        if (std::fabs(f) >= std::fabs(x))
            c += (f - t) + x;
        else
            c += (x - t) + f;
        f = t;
    }
    if (c != 0.0 && std::isfinite(c)) f += c;
    return f;
}

std::string Card::text() const { return raw.size() > 2 ? raw.substr(2) : std::string(); }

bool read_card(const std::string &latin1_line, Card &card) { return parse_card(latin1_line, card); }
std::vector<std::string> latin1_splitlines(const std::string &s) { return py_splitlines(s); }
std::vector<std::string> latin1_split(const std::string &s) { return py_split(s); }
std::string latin1_upper(const std::string &s, std::size_t *length) { return py_upper(s, length); }
std::string latin1_to_utf8(const std::string &s) { return utf8(s); }
bool latin1_isspace(unsigned char c) { return py_isspace(c); }
std::string format_c_locale(const char *fmt, double x) { return format_c(fmt, x); }
bool latin1_float(const std::string &token, double &value) { return py_float(token, value); }
std::string latin1_strip(const std::string &s) { return py_strip(s); }
std::string dump_bits(double x) { return hex_bits(x); }
std::string dump_hex(const std::string &s) { return hex_bytes(s); }

}  // namespace nec5
}  // namespace mw

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif
