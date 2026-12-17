// momwire#2111: how a refusal names a solver wire, the C++ twin of
// `_wire_spec.wire_name(labels, w, bare=True)`.
//
// `labels` is one list of the deck's own GW tags per solver wire (a chain the
// importer merged into one wire carries every tag of it), or null for a
// caller with none; an empty list is Python's None entry. With tags the
// message names them, as the deck reader can find them; without, it keeps
// the front cores' old words, `wire <index>`, so Python and C++ print one
// sentence either way.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace mw {

template <class Int>
std::string wire_name(const std::vector<std::vector<Int>> *labels, long long w) {
    if (labels != nullptr && w >= 0 && static_cast<std::size_t>(w) < labels->size()) {
        const std::vector<Int> &tags = (*labels)[static_cast<std::size_t>(w)];
        if (tags.size() == 1) return "wire " + std::to_string(static_cast<long long>(tags[0]));
        if (tags.size() > 1) {
            std::string out = "wires ";
            for (std::size_t i = 0; i + 1 < tags.size(); i++)
                out += (i ? ", " : "") + std::to_string(static_cast<long long>(tags[i]));
            return out + " and " + std::to_string(static_cast<long long>(tags.back())) + " (chained into one)";
        }
    }
    return "wire " + std::to_string(w);
}

}  // namespace mw
