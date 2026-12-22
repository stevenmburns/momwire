// Python's `repr()` of a float and of a str, and its `format(x, ".Ng")` of a
// float, for C++ text that must read as
// the Python route's does (refusals, argument errors). One copy: the
// accelerator extensions and the standalone executables include it.
//
// All are header-only and locale-free: the float digits are read out of
// `%e` by character class, and read back with no decimal point in the
// string, so neither the process's LC_NUMERIC nor a C-locale API is needed.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace mw {
namespace pytext {

namespace repr_detail {

// `a` (finite, > 0) to p significant digits, correctly rounded (printf's
// `%.*e`): the digit string and the decimal exponent of its first digit.
inline void round_digits(double a, int p, std::string &digits, int &exp10) {
    std::vector<char> buf(static_cast<std::size_t>(p) + 32);
    std::snprintf(buf.data(), buf.size(), "%.*e", p - 1, a);
    digits.clear();
    const char *c = buf.data();
    for (; *c != 'e' && *c != 'E' && *c != '\0'; c++)
        if (*c >= '0' && *c <= '9') digits += *c;
    exp10 = *c != '\0' ? std::atoi(c + 1) : 0;
}

// The double `digits` x 10^(exp10 - len + 1) reads back as (round to nearest).
inline double read_back(const std::string &digits, int exp10) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%se%d", digits.c_str(),
                  exp10 - static_cast<int>(digits.size()) + 1);
    return std::strtod(buf, nullptr);
}

// One unit up in the last digit (9.99 -> 10.0 carries into the exponent).
inline void digits_up(std::string &digits, int &exp10) {
    std::size_t k = digits.size();
    while (k > 0 && digits[k - 1] == '9') digits[--k] = '0';
    if (k > 0) {
        digits[k - 1]++;
    } else {
        digits.insert(digits.begin(), '1');
        digits.pop_back();
        exp10++;
    }
}

}  // namespace repr_detail

// One code point of UTF-8 at `i`, or -1 (an invalid byte, consumed alone).
inline long decode_one(const std::string &s, std::size_t &i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    int len = 0;
    long cp = 0;
    if (c < 0x80) {
        i += 1;
        return c;
    } else if (c >= 0xc2 && c <= 0xdf) {
        len = 2;
        cp = c & 0x1f;
    } else if (c >= 0xe0 && c <= 0xef) {
        len = 3;
        cp = c & 0x0f;
    } else if (c >= 0xf0 && c <= 0xf4) {
        len = 4;
        cp = c & 0x07;
    } else {
        i += 1;
        return -1;
    }
    if (i + len > s.size()) {
        i += 1;
        return -1;
    }
    for (int k = 1; k < len; k++) {
        const unsigned char d = static_cast<unsigned char>(s[i + k]);
        if ((d & 0xc0) != 0x80) {
            i += 1;
            return -1;
        }
        cp = (cp << 6) | (d & 0x3f);
    }
    // overlong, surrogate, past U+10FFFF: Python's strict UTF-8 refuses them
    if ((len == 3 && cp < 0x800) || (len == 4 && (cp < 0x10000 || cp > 0x10ffff)) ||
        (cp >= 0xd800 && cp <= 0xdfff)) {
        i += 1;
        return -1;
    }
    i += len;
    return cp;
}

// Python's `str.isspace` over the code points a UTF-8 path can carry.
inline bool unicode_space(long cp) {
    return (cp >= 0x09 && cp <= 0x0d) || (cp >= 0x1c && cp <= 0x20) || cp == 0x85 ||
           cp == 0xa0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 ||
           cp == 0x2029 || cp == 0x202f || cp == 0x205f || cp == 0x3000;
}

// `repr(x)` of a Python float (CPython's `float_repr_style == 'short'`): the
// shortest digit string that reads back as x, the nearest such when several
// do; fixed notation for 1e-4 <= |x| < 1e16, else `d.ddde+XX`.
//
// The p-digit candidate printf rounds to is the nearest p-digit decimal, so
// if any p-digit decimal reads back, it does -- except at a power of two,
// whose rounding interval is half as wide below as above: there the nearest
// can fall just outside below while the next one up reads back, and that one
// is CPython's answer.
inline std::string py_repr(double x) {
    using namespace repr_detail;
    if (std::isnan(x)) return "nan";
    if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
    if (x == 0.0) return std::signbit(x) ? "-0.0" : "0.0";
    const double a = std::fabs(x);
    std::string digits;
    int exp10 = 0;
    for (int p = 1; p <= 17; p++) {
        round_digits(a, p, digits, exp10);
        const double back = read_back(digits, exp10);
        if (back == a) break;
        if (back < a) {
            std::string up = digits;
            int up_exp = exp10;
            digits_up(up, up_exp);
            if (read_back(up, up_exp) == a) {
                digits = up;
                exp10 = up_exp;
                break;
            }
        }
    }
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    const int nd = static_cast<int>(digits.size());
    const int decpt = exp10 + 1;  // digits before the decimal point
    std::string out;
    if (decpt <= -4 || decpt > 16) {
        out = digits.substr(0, 1);
        if (nd > 1) out += "." + digits.substr(1);
        char buf[16];
        std::snprintf(buf, sizeof buf, "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
        out += buf;
    } else if (decpt <= 0) {
        out = "0." + std::string(static_cast<std::size_t>(-decpt), '0') + digits;
    } else if (decpt >= nd) {
        out = digits + std::string(static_cast<std::size_t>(decpt - nd), '0') + ".0";
    } else {
        out = digits.substr(0, static_cast<std::size_t>(decpt)) + "." +
              digits.substr(static_cast<std::size_t>(decpt));
    }
    return std::signbit(x) ? "-" + out : out;
}

// `format(x, f".{n}g")` of a Python float (`"g"` itself is n = 6): C's `%g`
// of the correctly rounded n digits, trailing zeros dropped, `d.ddde+XX`
// when the rounded decimal exponent is below -4 or not below n. n = 0 is 1,
// as in Python. Python's spellings of the non-finite values (no `-nan`).
inline std::string py_format_g(double x, int n = 6) {
    using namespace repr_detail;
    if (std::isnan(x)) return "nan";
    if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
    if (x == 0.0) return std::signbit(x) ? "-0" : "0";
    const int p = n > 0 ? n : 1;
    std::string digits;
    int exp10 = 0;
    round_digits(std::fabs(x), p, digits, exp10);
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    const int nd = static_cast<int>(digits.size());
    std::string out = std::signbit(x) ? "-" : "";
    if (exp10 < -4 || exp10 >= p) {
        out += digits[0];
        if (nd > 1) out += "." + digits.substr(1);
        char buf[16];
        std::snprintf(buf, sizeof buf, "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
        out += buf;
    } else if (exp10 < 0) {
        out += "0." + std::string(static_cast<std::size_t>(-exp10 - 1), '0') + digits;
    } else if (exp10 + 1 >= nd) {
        out += digits + std::string(static_cast<std::size_t>(exp10 + 1 - nd), '0');
    } else {
        out += digits.substr(0, static_cast<std::size_t>(exp10) + 1) + "." +
               digits.substr(static_cast<std::size_t>(exp10) + 1);
    }
    return out;
}

// `repr(s)` of a Python str decoded from these bytes with surrogateescape
// (an invalid byte b is U+DC00+b), as OSError and an f-string's `!r` spell an
// argv string or a path. `str.isprintable` is approximated by its categories
// for the code points a path carries: controls, the C1 block, U+00A0 /
// U+00AD, the spaces and format characters, private use and surrogates are
// escaped; the rest are printed as their UTF-8.
inline std::string py_repr(const std::string &bytes) {
    std::vector<long> cps;
    for (std::size_t i = 0; i < bytes.size();) {
        const std::size_t at = i;
        long cp = decode_one(bytes, i);
        if (cp < 0) cp = 0xdc00 + static_cast<unsigned char>(bytes[at]);
        cps.push_back(cp);
    }
    bool has_single = false, has_double = false;
    for (long cp : cps) {
        has_single = has_single || cp == '\'';
        has_double = has_double || cp == '"';
    }
    const char quote = has_single && !has_double ? '"' : '\'';
    std::string out(1, quote);
    char buf[32];
    for (long cp : cps) {
        if (cp == quote || cp == '\\') {
            out += '\\';
            out += static_cast<char>(cp);
        } else if (cp == '\t') {
            out += "\\t";
        } else if (cp == '\n') {
            out += "\\n";
        } else if (cp == '\r') {
            out += "\\r";
        } else if (cp < 0x20 || (cp >= 0x7f && cp <= 0xa0) || cp == 0xad) {
            std::snprintf(buf, sizeof buf, "\\x%02lx", cp);
            out += buf;
        } else if (cp < 0x7f) {
            out += static_cast<char>(cp);
        } else if (unicode_space(cp) || (cp >= 0x200b && cp <= 0x200f) ||
                   (cp >= 0x202a && cp <= 0x202e) || (cp >= 0x2060 && cp <= 0x206f) ||
                   cp == 0xfeff || (cp >= 0xfff9 && cp <= 0xfffb) ||
                   (cp >= 0xd800 && cp <= 0xdfff) || (cp >= 0xe000 && cp <= 0xf8ff)) {
            if (cp <= 0xff)
                std::snprintf(buf, sizeof buf, "\\x%02lx", cp);
            else if (cp <= 0xffff)
                std::snprintf(buf, sizeof buf, "\\u%04lx", cp);
            else
                std::snprintf(buf, sizeof buf, "\\U%08lx", cp);
            out += buf;
        } else if (cp < 0x800) {
            out += static_cast<char>(0xc0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3f));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xe0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
            out += static_cast<char>(0x80 | (cp & 0x3f));
        } else {
            out += static_cast<char>(0xf0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3f));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
            out += static_cast<char>(0x80 | (cp & 0x3f));
        }
    }
    out += quote;
    return out;
}

}  // namespace pytext
}  // namespace mw
