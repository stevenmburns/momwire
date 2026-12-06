// A deck's feature pragma cards (`_features.deck_pragmas`): every
// `CM momwire: <name>` card's name, lower-cased, in deck order, once each.
// The reader is the registry's, character for character
// (tests/test_deck_pragma.py): a CM card (any case, after blanks), then
// "momwire:" (any case, after blanks), then blanks, then the name -- the
// ASCII letters, digits and underscores that follow.
//
// One copy for the two C++ readers: the executables' main
// (standalone/momwire_razor2p.cpp's `DeckPragmas`) and the no-interpreter
// printout driver (scripts/core_split/nec5_bspline_printout_driver.cpp),
// which answers the fixture decks as the executable does (momwire#2237).
#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <string>
#include <vector>

namespace mw {
namespace pragmas {

inline bool pragma_blank(char c) { return c == ' ' || c == '\t'; }

inline std::vector<std::string> deck_pragmas(const std::string &text) {
    std::vector<std::string> names;
    std::size_t at = 0;
    while (at <= text.size()) {
        std::size_t end = text.find_first_of("\r\n", at);
        if (end == std::string::npos) end = text.size();
        std::size_t k = at;
        while (k < end && pragma_blank(text[k])) k++;
        const bool cm = end - k >= 2 && (text[k] == 'C' || text[k] == 'c') &&
                        (text[k + 1] == 'M' || text[k + 1] == 'm');
        if (cm) {
            k += 2;
            while (k < end && pragma_blank(text[k])) k++;
            static const char prefix[] = "momwire:";
            const std::size_t n = sizeof prefix - 1;
            bool match = end - k >= n;
            for (std::size_t j = 0; match && j < n; j++)
                match = std::tolower(static_cast<unsigned char>(text[k + j])) == prefix[j];
            if (match) {
                k += n;
                while (k < end && pragma_blank(text[k])) k++;
                std::string name;
                for (; k < end; k++) {
                    const unsigned char c = static_cast<unsigned char>(text[k]);
                    const bool word = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                                      (c >= '0' && c <= '9') || c == '_';
                    if (!word) break;
                    name += static_cast<char>(std::tolower(c));
                }
                if (!name.empty() && std::find(names.begin(), names.end(), name) == names.end())
                    names.push_back(name);
            }
        }
        at = end + 1;
    }
    return names;
}

}  // namespace pragmas
}  // namespace mw
