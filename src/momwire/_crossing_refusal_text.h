// `_medium_spec.CROSSING_REFUSAL`: the tail every interface-crossing sentence
// ends in, word for word, for the C++ front halves that print it (razor's
// `wire_media`, bs2's ends-in-the-plane refusal, momwire#2057). One copy so
// the two cannot drift; the Python text is the reference and the printout
// gates hold them equal.
#pragma once

namespace mw {

inline constexpr const char *kCrossingRefusalText =
    "momwire serves "
    "wires wholly at or above the interface, wires strictly below it, and "
    "current CROSSING it only through a crossing junction (momwire#524 "
    "phase 2): split the wire AT the interface into a below wire whose end "
    "stands in the plane and an above wire starting there, and declare the "
    "junction between them - that deck is served, with continuity of "
    "current and the interface slope condition emerging from the fill "
    "itself. A single polyline with points on both sides is not split for "
    "you here, because feeds, loads, junctions and per-wire results are "
    "keyed on its wire index and a split would renumber them; the deck seams "
    "split a card wire at the plane themselves and keep its addresses (the "
    "NEC-2 portal since momwire#667, the EZNEC seam since momwire#1281). "
    "Alternatively leave the "
    "buried part DETACHED (a buried radial screen under a base-fed "
    "vertical is served that way, momwire#553), or raise the whole wire "
    "clear of the interface";

}  // namespace mw
