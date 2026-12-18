// The NEC-4.2 slot's seam front in C++ (see `_nec4_seam_core.h`). Each
// function names the Python it copies. The order of the checks, and so which
// refusal a deck hears first, is Python's.
#include "_nec4_seam_core.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mw {
namespace nec4 {

using nec5::Card;
using nec5::ErrorKind;
using nec5::ParseError;

namespace {

typedef long long ll;

// `_nec4.Nec4Refusal`: a deck this slot does not print.
struct Refusal : std::runtime_error {
    std::string message;
    explicit Refusal(const std::string &m) : std::runtime_error(m), message(m) {}
};

[[noreturn]] void refuse(const std::string &message) { throw Refusal(message); }

// `_nec4._unmeasured`
[[noreturn]] void unmeasured(const std::string &what) {
    refuse(what + " is not served by this engine's NEC-4.2 printout: no captured NEC-4.2 printout "
                  "shows how it prints");
}

std::string S(const Int &v) { return v.str(); }

bool one_of(const std::string &m, std::initializer_list<const char *> set) {
    for (const char *s : set)
        if (m == s) return true;
    return false;
}

bool is_execute(const std::string &m) { return one_of(m, {"RP", "XQ", "NE", "NH"}); }

// `_printout._post_ge_cards`: every card after GE, re-tokenized from the
// deck's own lines, through EN.
std::vector<Card> post_ge_cards(const std::string &text) {
    std::vector<Card> cards;
    bool seen_ge = false;
    for (const std::string &line : nec5::latin1_splitlines(text)) {
        Card card;
        if (!nec5::read_card(line, card)) continue;
        if (!seen_ge) {
            seen_ge = card.mnemonic == "GE";
            continue;
        }
        cards.push_back(card);
        if (card.mnemonic == "EN") break;
    }
    return cards;
}

// `portal._portal.parse_deck(text, dialect=...)`: the nec4 slot's, or the
// nec2 portal's (momwire#2065), whose walk differs in two cards: CW is no
// geometry card of the nec2 dialect, and EK does not keep a run of LD cards
// open there (`ld_run_transparent`).
PortalDeck parse_deck(const std::string &text, Dialect dialect = Dialect::nec4) {
    PortalDeck d;
    d.model = parse(text, dialect);
    const bool nec4 = dialect == Dialect::nec4;
    const Model &model = d.model;
    std::vector<Card> loads;
    std::vector<PortalSource> sources;
    bool has_mp = false, has_pt = false, has_pq = false;
    Int mp[2];
    CardFields4 pt, pq;
    bool sources_stale = false;
    bool ld_run_open = false;  // `ld_run_open` (momwire#1812)
    std::size_t executes = 0;
    for (const std::string &line : nec5::latin1_splitlines(text)) {
        Card card;
        if (!nec5::read_card(line, card)) continue;
        const std::string &m = card.mnemonic;
        if (m == "NX" || m == "EN") break;
        if (m == "CM" || m == "CE") {
            d.comments.push_back(nec5::latin1_to_utf8(card.text()));
            continue;
        }
        if (one_of(m, {"GW", "GA", "GH", "GM", "GS", "GX", "GR", "GE"}) || (nec4 && m == "CW")) {
            d.geometry.push_back(card);
            continue;
        }
        d.data_cards.push_back(card);
        // the run of LD cards (momwire#1812): the first LD of a new run clears
        // the table as LD -1 does; PT, PQ, MP and EK (nec4) keep a run open
        const bool opens_a_run = m == "LD" && !ld_run_open;
        if (!(one_of(m, {"PT", "PQ", "MP"}) || (nec4 && m == "EK"))) ld_run_open = m == "LD";
        if (m == "LD") {
            if (card.i(0) == Int(-1) || opens_a_run) loads.clear();
            if (card.i(0) != Int(-1)) loads.push_back(card);
        } else if (m == "MP") {
            has_mp = true;
            mp[0] = card.i(0);
            mp[1] = card.i(1);
        } else if (m == "PT") {
            has_pt = true;
            pt = CardFields4{card.i(0), card.i(1), card.i(2), card.i(3)};
        } else if (m == "PQ") {
            has_pq = true;
            pq = CardFields4{card.i(0), card.i(1), card.i(2), card.i(3)};
        } else if (m == "EX") {
            if (sources_stale) {
                sources.clear();
                sources_stale = false;
            }
            // EX 0 at zero volts drives at 1 V (momwire#2412), the dialect's
            // own read; any other type keeps the card's two fields
            sources.push_back(PortalSource{card.i(1), card.i(2),
                                           card.i(0).is_zero()
                                               ? ex0_volts(card)
                                               : std::complex<double>(card.f(4), card.f(5))});
        } else if (is_execute(m)) {
            std::size_t k = executes++;
            bool armed = k < model.groups.size() && model.group_ran[k];
            d.group_ran.push_back(armed);
            PortalGroup g;
            if (armed) {
                const ExecuteGroup &a = model.groups[k];
                g.sources = sources;
                g.freqs_mhz = a.frequencies;
                g.refilled = a.refilled;
                if (m != "XQ") {
                    g.has_report = true;
                    g.report = card;
                }
                g.has_mp = has_mp;
                g.mp_processors = mp[0];
                g.mp_block_size = mp[1];
                g.has_pt = has_pt;
                g.pt = pt;
                g.has_pq = has_pq;
                g.pq = pq;
                g.ek = a.extended_kernel;
                g.refilled_partial = a.refilled_partial;
                g.environment = a.environment;
                g.loads = loads;
                sources_stale = true;
            }
            d.groups.push_back(g);
        }
    }
    d.loads = loads;
    d.ground = model.ground;
    d.has_second_medium = model.has_second_medium;
    d.second_medium = model.second_medium;
    d.ground_plane_flag = model.ground_plane_flag;
    d.ground_plane_interpolates = model.ground_plane_interpolates;
    d.quiet = model.quiet;
    d.has_reduced_field = model.has_reduced_field;
    d.reduced_field = model.reduced_field;
    d.structure = geometry_of(d.geometry, dialect);
    return d;
}

// `_nec4._further_tables`
void further_tables(const std::string &text, const PortalDeck &deck, StructureSeam &out) {
    std::vector<std::pair<ll, Card>> numbered;
    std::vector<Card> cards = post_ge_cards(text);
    for (std::size_t i = 0; i < cards.size(); i++)
        if (is_execute(cards[i].mnemonic)) numbered.push_back({static_cast<ll>(i + 1), cards[i]});
    if (numbered.size() != deck.group_ran.size())
        refuse(std::to_string(numbered.size()) + " execute cards against " +
               std::to_string(deck.group_ran.size()) +
               " execute runs: this engine cannot place the card echo");
    ll run = -1;
    for (std::size_t index = 0; index < numbered.size(); index++) {
        if (deck.group_ran[index]) {
            run = static_cast<ll>(index);
            out.echo_at.push_back(numbered[index].first);
            continue;
        }
        out.echo_at.push_back(-1);
        const Card &card = numbered[index].second;
        if (one_of(card.mnemonic, {"RP", "NE", "NH"})) {
            auto it = std::find_if(out.further.begin(), out.further.end(),
                                   [&](const auto &kv) { return kv.first == run; });
            if (it == out.further.end()) {
                out.further.push_back({run, {}});
                it = out.further.end() - 1;
            }
            it->second.push_back({numbered[index].first, card});
        }
    }
}

// `_nec4._served_table`
void served_table(const Card &card) {
    if (card.mnemonic != "RP") return;
    if (!card.i(0).is_zero()) unmeasured("RP mode " + S(card.i(0)));
    Int xnda = card.i(3);
    // `_SERVED_XNDA`: X = 1, N = 0 to 5, D = 0 or 1, A = 0 to 3
    bool served = false;
    for (int n = 0; n < 6; n++)
        for (int d = 0; d < 2; d++)
            for (int a = 0; a < 4; a++) served = served || xnda == Int(1000 + 100 * n + 10 * d + a);
    if (!served) unmeasured("RP with XNDA " + S(xnda));
    if (card.f(8) < 0.0) unmeasured("RP at a negative range");
}

// `_nec4._served_geometry`
void served_geometry(const PortalDeck &deck) {
    std::vector<std::string> seen;
    auto saw = [&](const char *m) { return std::find(seen.begin(), seen.end(), m) != seen.end(); };
    for (const Card &card : deck.geometry) {
        const std::string &m = card.mnemonic;
        if (!one_of(m, {"GW", "GA", "GH", "CW", "GS", "GM", "GX", "GE"})) unmeasured("the " + m + " geometry card");
        if (m == "GS" && (!card.i(0).is_zero() || !card.i(1).is_zero()))
            unmeasured("GS scaling a range of tags");
        // several GM cards, and wire cards between them, are measured (p92-p96,
        // momwire#1694); GS stays at most one, and last
        if (m == "GS" && saw("GS")) unmeasured("a second GS card");
        if (one_of(m, {"GW", "GA", "GH", "CW"}) && saw("GS")) unmeasured("a " + m + " card after a GS card");
        if (m == "GM" && saw("GS")) unmeasured("a GM card after a GS card");
        if (m == "GX" && saw("GS")) unmeasured("a GX card after a GS card");
        seen.push_back(m);
    }
}

// `_nec4._a_new_frequency`
bool a_new_frequency(const std::vector<Card> &cards, ll previous, ll number) {
    bool fr = false, all = true;
    ll n = static_cast<ll>(cards.size());
    ll lo = std::max<ll>(0, std::min(previous, n)), hi = std::max<ll>(0, std::min(number, n));
    for (ll k = lo; k < hi; k++) {
        const std::string &m = cards[static_cast<std::size_t>(k)].mnemonic;
        fr = fr || m == "FR";
        // `_serve._LATER_SEQUENCE_CARDS`: PT between the runs is print control (momwire#1696)
        all = all && one_of(m, {"EX", "RP", "NE", "NH", "PQ", "XQ", "FR", "PT"});
    }
    return fr && all;
}

// `_nec4._served_shape`
void served_shape(const std::string &text, const PortalDeck &deck, StructureSeam &out) {
    served_geometry(deck);
    for (const Card &card : deck.data_cards) {
        if (!one_of(card.mnemonic, {"GN", "GD", "FR", "EX", "LD", "TL", "NT", "PQ", "PT", "RP", "NE", "NH",
                                    "XQ", "EN", "EK"}))
            unmeasured("the " + card.mnemonic + " card");
        if (card.mnemonic == "GD" && card.i(0) != Int(2)) unmeasured("GD " + S(card.i(0)));
        if (card.mnemonic == "PT" && card.i(0) != Int(-1)) unmeasured("PT " + S(card.i(0)));
    }
    std::vector<ll> runs;
    for (std::size_t i = 0; i < deck.group_ran.size(); i++)
        if (deck.group_ran[i]) runs.push_back(static_cast<ll>(i));
    auto group = [&](ll i) -> const PortalGroup & { return deck.groups[static_cast<std::size_t>(i)]; };
    auto echo = [&](ll i) { return out.echo_at[static_cast<std::size_t>(i)]; };
    if (runs.empty()) unmeasured("a deck with no execute card");
    if (runs.size() > 1) {
        for (std::size_t k = 0; k + 1 < runs.size(); k++)
            if (group(runs[k]).freqs_mhz.size() != 1) unmeasured("several execute cards over a frequency sweep");
        std::vector<Card> cards = post_ge_cards(text);
        for (std::size_t k = 1; k < runs.size(); k++) {
            const PortalGroup &g = group(runs[k]);
            if (!(g.refilled || g.refilled_partial)) continue;
            if (!a_new_frequency(cards, echo(runs[k - 1]), echo(runs[k])))
                unmeasured("a later execute card after a card that refills the matrix");
        }
    }
    std::vector<ll> gd_at;
    {
        std::vector<Card> cards = post_ge_cards(text);
        for (std::size_t i = 0; i < cards.size(); i++)
            if (cards[i].mnemonic == "GD") gd_at.push_back(static_cast<ll>(i + 1));
    }
    for (ll index : runs) {
        const PortalGroup &g = group(index);
        if (g.environment.ground.kind == Ground::finite_fast)
            unmeasured("the GN 0 reflection-coefficient ground");
        if (g.pq_restricted()) unmeasured("a PQ card restricted to a segment range");
        if (g.has_report) served_table(g.report);
        for (const auto &kv : out.further) {
            if (kv.first != index) continue;
            for (const auto &nc : kv.second) {
                const std::string &mn = nc.second.mnemonic;
                if (g.freqs_mhz.size() != 1)
                    unmeasured("a further " + mn + " card after a frequency sweep's execute card");
                for (ll at : gd_at)
                    if (echo(index) < at && at < nc.first)
                        unmeasured("a further " + mn + " card after a GD card read since the run it follows");
                served_table(nc.second);
            }
        }
    }
    out.plan = runs;
}

// `np.round(x, 9)`, as `_wire_spec._vertex_key` rounds a vertex.
double round9(double x) { return std::nearbyint(x * 1e9) / 1e9 + 0.0; }

// `_nec4._tag_list`
std::string tag_list(const std::vector<Int> &tags) {
    std::vector<std::string> shown;
    for (std::size_t k = 0; k < tags.size() && k < 6; k++) shown.push_back(tags[k].str());
    if (tags.size() > 6) shown.push_back(std::to_string(tags.size() - 6) + " more");
    if (shown.size() == 1) return "tag " + shown[0];
    std::string out = "tags ";
    for (std::size_t k = 0; k + 1 < shown.size(); k++) out += (k ? ", " : "") + shown[k];
    return out + " and " + shown.back();
}

// `_nec4.duplicate_wire_refusal(deck.structure)`: the sentence, or "" when
// no two rows coincide. The search is `_wire_spec.find_duplicated_wires`'
// over each row's two ends. `portal`: the NEC-2 portal's sentence
// (momwire#2115), `_nec4.duplicate_wire_refusal(..., portal=True)`.
std::string duplicate_wire_refusal(const Geometry &g, bool portal = false) {
    const std::vector<GeometryWire> &wires = g.wires;
    if (wires.empty()) return "";
    double scale = 1.0;
    for (const GeometryWire &w : wires)
        for (int c = 0; c < 3; c++) scale = std::max(scale, std::max(std::fabs(w.p1[c]), std::fabs(w.p2[c])));
    const double tol = 1e-12 * scale;
    typedef std::vector<std::array<double, 3>> Key;
    std::map<Key, std::size_t> seen;
    std::vector<std::pair<std::size_t, std::vector<Int>>> sets;  // first row, its tags
    std::vector<Int> copies;
    const auto has = [](const std::vector<Int> &v, const Int &t) {
        return std::find(v.begin(), v.end(), t) != v.end();
    };
    for (std::size_t i = 0; i < wires.size(); i++) {
        const GeometryWire &w = wires[i];
        Key fwd = {{round9(w.p1[0]), round9(w.p1[1]), round9(w.p1[2])},
                   {round9(w.p2[0]), round9(w.p2[1]), round9(w.p2[2])}};
        Key rev(fwd.rbegin(), fwd.rend());
        const Key &key = std::min(fwd, rev);
        auto it = seen.find(key);
        if (it == seen.end()) {
            seen[key] = i;
            continue;
        }
        const GeometryWire &t = wires[it->second];
        // `np.max(np.abs(twin - pl)) <= tol`, forward then reversed: a NaN
        // difference fails it
        bool fwd_ok = true, rev_ok = true;
        double fmax = 0.0, rmax = 0.0;
        for (int c = 0; c < 3; c++) {
            const double d[2] = {std::fabs(t.p1[c] - w.p1[c]), std::fabs(t.p2[c] - w.p2[c])};
            const double r[2] = {std::fabs(t.p1[c] - w.p2[c]), std::fabs(t.p2[c] - w.p1[c])};
            for (int e = 0; e < 2; e++) {
                if (std::isnan(d[e])) fwd_ok = false;
                if (std::isnan(r[e])) rev_ok = false;
                fmax = std::max(fmax, d[e]);
                rmax = std::max(rmax, r[e]);
            }
        }
        if (!((fwd_ok && fmax <= tol) || (rev_ok && rmax <= tol))) continue;
        const std::size_t first = it->second;
        auto set = std::find_if(sets.begin(), sets.end(), [&](const auto &s) { return s.first == first; });
        if (set == sets.end()) {
            sets.push_back({first, {t.tag}});
            set = sets.end() - 1;
        }
        if (!has(set->second, w.tag)) set->second.push_back(w.tag);
        if (!has(copies, w.tag)) copies.push_back(w.tag);
    }
    if (sets.empty()) return "";
    std::string named;
    for (std::size_t k = 0; k < sets.size() && k < 6; k++) named += (k ? "; " : "") + tag_list(sets[k].second);
    if (sets.size() > 6) named += "; and " + std::to_string(sets.size() - 6) + " more sets";
    if (portal)
        return "the deck lists a wire more than once: the GW wires of " + named +
               " coincide, end for end in either direction, so each set is one conductor written more than once "
               "and the current has no unique split between the copies. This engine's NEC-2 portal meshes each "
               "wire in pieces on this basis and cannot merge the copies whole, so it would print rounding "
               "residue for the pieces left over: delete the " +
               std::string(copies.size() == 1 ? "copy" : "copies") + " (" + tag_list(copies) +
               ") and run the deck again - momwire#2115";
    return "the deck lists a wire more than once: the GW wires of " + named +
           " coincide, end for end in either direction, so each set is one conductor written more than once "
           "and the current has no unique split between the copies. This engine's NEC-4.2 slot does not "
           "merge them, and NEC-4.2 refuses such a deck too: delete the " +
           std::string(copies.size() == 1 ? "copy" : "copies") + " (" + tag_list(copies) +
           ") and run the deck again - momwire#2107";
}

// NEC-4.2's refusal of intersecting segments (`_nec4.segment_intersection_refusal`).
constexpr double kIntersectBound = 1e-3;  // `_nec4._INTERSECT_BOUND`

// `_nec4._segment_check_refuses`
bool segment_check_refuses(const PortalDeck &deck) {
    const Card *ge = nullptr;
    for (const Card &card : deck.geometry)
        if (card.mnemonic == "GE") ge = &card;
    return ge == nullptr || (-0.5 <= ge->f(1) && ge->f(1) < 1.5);
}

struct Seg {
    double a[3], u[3];
    std::size_t row;
};

double dot3(const double *x, const double *y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; }
double clamp01(double x) { return std::min(1.0, std::max(0.0, x)); }

// `_nec4._along`: {both ends of p0-p1 within `bound` of the line a + s u,
// overlap of the two along it greater than `bound`}
std::pair<bool, bool> along(const double *p0, const double *p1, const double *a, const double *u, double uu,
                            double length, double bound) {
    double w0[3], w1[3], r0[3], r1[3];
    for (int c = 0; c < 3; c++) {
        w0[c] = p0[c] - a[c];
        w1[c] = p1[c] - a[c];
    }
    const double t0 = dot3(w0, u) / uu, t1 = dot3(w1, u) / uu;
    for (int c = 0; c < 3; c++) {
        r0[c] = w0[c] - u[c] * t0;
        r1[c] = w1[c] - u[c] * t1;
    }
    const bool near = std::sqrt(dot3(r0, r0)) < bound && std::sqrt(dot3(r1, r1)) < bound;
    const double lo = std::max(0.0, std::min(t0, t1));
    const double hi = std::min(1.0, std::max(t0, t1));
    return {near, (hi - lo) * length > bound};
}

// `_nec4._pairs_intersect`, one pair
bool pair_intersects(const Seg &p, const Seg &q) {
    const double *a = p.a, *u = p.u, *c = q.a, *v = q.u;
    const double uu = dot3(u, u), vv = dot3(v, v);
    const double li = std::sqrt(uu), lj = std::sqrt(vv);
    const double bound = kIntersectBound * std::min(li, lj);
    double w[3];
    for (int k = 0; k < 3; k++) w[k] = a[k] - c[k];
    const double b_ = dot3(u, v), d_ = dot3(u, w), e_ = dot3(v, w);
    const double den = uu * vv - b_ * b_;
    double s = den > 0.0 ? (b_ * e_ - vv * d_) / den : 0.0;
    s = clamp01(s);
    double t = (b_ * s + e_) / vv;
    if (t < 0.0)
        s = clamp01(-d_ / uu);
    else if (t > 1.0)
        s = clamp01((b_ - d_) / uu);
    t = clamp01(t);
    double gap[3];
    for (int k = 0; k < 3; k++) gap[k] = (a[k] + u[k] * s) - (c[k] + v[k] * t);
    const bool near = std::sqrt(dot3(gap, gap)) < bound;
    const bool end_i = std::min(s, 1.0 - s) * li <= bound;
    const bool end_j = std::min(t, 1.0 - t) * lj <= bound;
    const bool crossing = near && !(end_i && end_j);
    double cv[3], au[3];
    for (int k = 0; k < 3; k++) {
        cv[k] = c[k] + v[k];
        au[k] = a[k] + u[k];
    }
    const std::pair<bool, bool> q_on_p = along(c, cv, a, u, uu, li, bound);
    if (q_on_p.first) return q_on_p.second;
    const std::pair<bool, bool> p_on_q = along(a, au, c, v, vv, lj, bound);
    if (p_on_q.first) return p_on_q.second;
    return crossing;
}

// `_nec4.intersecting_segments(structure)`: every pair of segments NEC-4.2's
// geometry check refuses as intersecting, 0-based, `i < j`, in order. The
// arithmetic is Python's, operation for operation (`_dot3` left to right, the
// same clamps), so the two copies agree on every pair; the candidate sweep is
// a superset either way and does not decide a verdict.
std::vector<std::pair<std::size_t, std::size_t>> intersecting_segments(const Geometry &g) {
    std::vector<Seg> segs;
    for (std::size_t row = 0; row < g.wires.size(); row++) {
        const GeometryWire &w = g.wires[row];
        for (long long k = 0; k < w.n_seg; k++) {
            // `_nec2_geometry._boundary`'s expression, at k and k + 1
            const double t0 = static_cast<double>(k) / static_cast<double>(w.n_seg);
            const double t1 = static_cast<double>(k + 1) / static_cast<double>(w.n_seg);
            Seg s;
            s.row = row;
            for (int c = 0; c < 3; c++) {
                const double d = w.p2[c] - w.p1[c];
                s.a[c] = w.p1[c] + d * t0;
                s.u[c] = (w.p1[c] + d * t1) - s.a[c];
            }
            segs.push_back(s);
        }
    }
    const std::size_t n = segs.size();
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    if (n == 0) return pairs;
    // boxes grown by each segment's own bound, swept along the axis of widest
    // spread (Python's candidate search)
    std::vector<std::array<double, 3>> lo(n), hi(n);
    std::vector<double> reach(n);
    double span_lo[3], span_hi[3];
    for (std::size_t i = 0; i < n; i++) {
        const Seg &s = segs[i];
        reach[i] = kIntersectBound * std::sqrt(dot3(s.u, s.u));
        for (int c = 0; c < 3; c++) {
            const double b = s.a[c] + s.u[c];
            lo[i][c] = std::min(s.a[c], b) - reach[i];
            hi[i][c] = std::max(s.a[c], b) + reach[i];
            span_lo[c] = i ? std::min(span_lo[c], lo[i][c]) : lo[i][c];
            span_hi[c] = i ? std::max(span_hi[c], hi[i][c]) : hi[i][c];
        }
    }
    int axis = 0;
    for (int c = 1; c < 3; c++)
        if (span_hi[c] - span_lo[c] > span_hi[axis] - span_lo[axis]) axis = c;
    std::vector<std::size_t> order(n);
    for (std::size_t i = 0; i < n; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t x, std::size_t y) { return lo[x][axis] < lo[y][axis]; });
    for (std::size_t p = 0; p < n; p++) {
        const std::size_t i = order[p];
        for (std::size_t q = p + 1; q < n; q++) {
            const std::size_t j = order[q];
            if (lo[j][axis] > hi[i][axis]) break;
            if (segs[i].row == segs[j].row) continue;
            // a segment of zero length is no segment (Python's `reach > 0`)
            if (!(reach[i] > 0.0) || !(reach[j] > 0.0)) continue;
            bool overlap = true;
            for (int c = 0; c < 3; c++) overlap = overlap && lo[i][c] <= hi[j][c] && lo[j][c] <= hi[i][c];
            if (!overlap) continue;
            // the pair in the order Python asks it, the earlier sweep row first
            if (pair_intersects(segs[i], segs[j])) pairs.push_back({std::min(i, j), std::max(i, j)});
        }
    }
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

// `_nec4.segment_intersection_refusal(structure)`: the sentence, or "".
std::string segment_intersection_refusal(const Geometry &g) {
    const std::vector<std::pair<std::size_t, std::size_t>> pairs = intersecting_segments(g);
    if (pairs.empty()) return "";
    std::vector<std::string> names;
    std::map<std::string, long long> seen;
    for (const GeometryWire &w : g.wires)
        for (long long k = 0; k < w.n_seg; k++) {
            const std::string tag = w.tag.str();
            names.push_back("tag " + tag + " segment " + std::to_string(++seen[tag]));
        }
    std::string named;
    for (std::size_t k = 0; k < pairs.size() && k < 6; k++)
        named += (k ? "; " : "") + names[pairs[k].first] + " and " + names[pairs[k].second];
    if (pairs.size() > 6) named += "; and " + std::to_string(pairs.size() - 6) + " more pairs";
    return "segments of the deck's wires intersect: " + named +
           ". Each pair comes closer than 1/1000 of the shorter segment's length at a point that is not a "
           "segment end of both, so the wires cross or overlap where the deck joins nothing. NEC-4.2 refuses "
           "such a deck at its geometry check, and this engine's NEC-4.2 slot does too: move the wires apart, "
           "or divide them so that both have a segment end where they meet, and run the deck again";
}

// `_nec4.render_structure` / `solve`, up to `DeckSolver`.
StructureSeam structure_seam(const std::string &text, const std::string &echo, bool closing,
                             const std::string &basis, bool refuse_duplicates) {
    StructureSeam s;
    s.deck_text = text;
    s.echo_text = echo;
    s.closing = closing;
    try {
        try {
            s.deck = parse_deck(text);
        } catch (const ParseError &e) {
            if (e.kind == ErrorKind::deck_error) refuse(e.message);
            throw;
        }
        further_tables(text, s.deck, s);
        served_shape(text, s.deck, s);
        // `_REFUSES_DUPLICATES` (momwire#2107): sinusoidal, bs2 and sg (bs1,
        // hmatrix and arrayblock have no C++ seam on this slot and build in
        // Python)
        if (refuse_duplicates && (basis == "sinusoidal" || basis == "bs2" || basis == "sg")) {
            const std::string why = duplicate_wire_refusal(s.deck.structure);
            if (!why.empty()) refuse(why);
        }
        // NEC-4.2's refusal of intersecting segments (Steve, 12-15), on every
        // basis; a deck the duplicate's sentence did not stop has no wire
        // listed twice here, since every basis this copy serves refuses one
        if (refuse_duplicates && segment_check_refuses(s.deck)) {
            const std::string why = segment_intersection_refusal(s.deck.structure);
            if (!why.empty()) refuse(why);
        }
        s.kind = StructureSeam::served;
    } catch (const Refusal &e) {
        s.kind = StructureSeam::refused;
        s.message = e.message;
    } catch (const ParseError &e) {
        s.kind = StructureSeam::raised;
        s.error_kind = e.kind;
        s.message = e.message;
    } catch (const Declined &e) {
        s.kind = StructureSeam::declined;
        s.message = e.what();
    }
    return s;
}

// --- the comparison format ---------------------------------------------------

struct Out {
    std::string s;
    void line(const std::string &l) { s += l + "\n"; }
    void cls(const std::string &p, const char *name) { line(p + " : " + name); }
    void seq(const std::string &p, const char *kind, std::size_t n) {
        line(p + " : " + kind + " " + std::to_string(n));
    }
    void none(const std::string &p) { line(p + " = None"); }
    void b(const std::string &p, bool v) { line(p + " = bool " + (v ? "True" : "False")); }
    void i(const std::string &p, const Int &v) { line(p + " = int " + v.str()); }
    void i(const std::string &p, ll v) { line(p + " = int " + std::to_string(v)); }
    void f(const std::string &p, double v) { line(p + " = float " + nec5::dump_bits(v)); }
    void c(const std::string &p, std::complex<double> v) {
        line(p + " = complex " + nec5::dump_bits(v.real()) + " " + nec5::dump_bits(v.imag()));
    }
    void str(const std::string &p, const std::string &utf8) { line(p + " = str " + nec5::dump_hex(utf8)); }
};

std::string at(const std::string &p, std::size_t k) { return p + "[" + std::to_string(k) + "]"; }

void dump_card(Out &o, const std::string &p, const Card &c) {
    o.cls(p, "Card");
    o.str(p + ".mnemonic", c.mnemonic);
    o.seq(p + ".values", "tuple", c.values.size());
    for (std::size_t k = 0; k < c.values.size(); k++) o.f(at(p + ".values", k), c.values[k]);
    o.str(p + ".raw", nec5::latin1_to_utf8(c.raw));
    if (c.has_trailer) {
        o.str(p + ".trailer", nec5::latin1_to_utf8(c.trailer));
    } else {
        o.none(p + ".trailer");
    }
}

void dump_cards(Out &o, const std::string &p, const std::vector<Card> &cards) {
    o.seq(p, "tuple", cards.size());
    for (std::size_t k = 0; k < cards.size(); k++) dump_card(o, at(p, k), cards[k]);
}

void dump_fields4(Out &o, const std::string &p, const char *name, bool has, const CardFields4 &v) {
    if (!has) return o.none(p);
    o.cls(p, name);
    o.i(p + ".flag", v.flag);
    o.i(p + ".tag", v.tag);
    o.i(p + ".first", v.first);
    o.i(p + ".last", v.last);
}

void dump_model_ground(Out &o, const std::string &p, const Ground &g) {
    switch (g.kind) {
        case Ground::none:
            return o.none(p);
        case Ground::pec:
            return o.str(p, "pec");
        default:
            o.seq(p, "tuple", 3);
            o.str(at(p, 0), g.kind == Ground::finite_fast ? "finite-fast" : "finite");
            o.f(at(p, 1), g.eps_r);
            o.f(at(p, 2), g.sigma);
    }
}

void dump_portal(Out &o, const std::string &p, const PortalDeck &d) {
    o.cls(p, "PortalDeck");
    o.seq(p + ".comments", "tuple", d.comments.size());
    for (std::size_t k = 0; k < d.comments.size(); k++) o.str(at(p + ".comments", k), d.comments[k]);
    dump_cards(o, p + ".geometry", d.geometry);
    dump_cards(o, p + ".data_cards", d.data_cards);
    o.seq(p + ".groups", "tuple", d.groups.size());
    for (std::size_t k = 0; k < d.groups.size(); k++) {
        std::string q = at(p + ".groups", k);
        if (!d.group_ran[k]) {
            o.none(q);
            continue;
        }
        const PortalGroup &g = d.groups[k];
        o.cls(q, "ExecuteGroup");
        o.seq(q + ".sources", "tuple", g.sources.size());
        for (std::size_t j = 0; j < g.sources.size(); j++) {
            std::string r = at(q + ".sources", j);
            o.seq(r, "tuple", 3);
            o.i(at(r, 0), g.sources[j].tag);
            o.i(at(r, 1), g.sources[j].seg);
            o.c(at(r, 2), g.sources[j].volts);
        }
        o.seq(q + ".freqs_mhz", "tuple", g.freqs_mhz.size());
        for (std::size_t j = 0; j < g.freqs_mhz.size(); j++) o.f(at(q + ".freqs_mhz", j), g.freqs_mhz[j]);
        o.b(q + ".refilled", g.refilled);
        if (g.has_report) {
            dump_card(o, q + ".report", g.report);
        } else {
            o.none(q + ".report");
        }
        if (g.has_mp) {
            o.cls(q + ".mp", "Multiprocessing");
            o.i(q + ".mp.processors", g.mp_processors);
            o.i(q + ".mp.block_size", g.mp_block_size);
        } else {
            o.none(q + ".mp");
        }
        dump_fields4(o, q + ".pt", "PrintControl", g.has_pt, g.pt);
        dump_fields4(o, q + ".pq", "ChargePrintControl", g.has_pq, g.pq);
        o.b(q + ".ek", g.ek);
        o.b(q + ".refilled_partial", g.refilled_partial);
        std::string e = q + ".environment";
        o.cls(e, "Environment");
        dump_model_ground(o, e + ".ground", g.environment.ground);
        o.f(e + ".ground_z", 0.0);
        if (g.environment.has_second_medium) {
            const SecondMedium &s = g.environment.second_medium;
            o.cls(e + ".second_medium", "SecondMedium");
            o.f(e + ".second_medium.eps_r", s.eps_r);
            o.f(e + ".second_medium.sigma", s.sigma);
            o.f(e + ".second_medium.edge_distance", s.edge_distance);
            o.f(e + ".second_medium.height", s.height);
        } else {
            o.none(e + ".second_medium");
        }
        dump_cards(o, q + ".loads", g.loads);
    }
    dump_cards(o, p + ".loads", d.loads);
    o.cls(p + ".ground", "Ground");
    const char *kind = d.ground.kind == Ground::none          ? "free"
                       : d.ground.kind == Ground::pec         ? "pec"
                       : d.ground.kind == Ground::finite_fast ? "refl"
                                                              : "sommerfeld";
    o.str(p + ".ground.kind", kind);
    bool media = d.ground.kind == Ground::finite_fast || d.ground.kind == Ground::finite;
    o.f(p + ".ground.eps_r", media ? d.ground.eps_r : 0.0);
    o.f(p + ".ground.sigma", media ? d.ground.sigma : 0.0);
    if (d.has_second_medium) {
        o.cls(p + ".second_medium", "SecondMedium");
        o.f(p + ".second_medium.eps_r2", d.second_medium.eps_r);
        o.f(p + ".second_medium.sigma2", d.second_medium.sigma);
        o.f(p + ".second_medium.edge_distance", d.second_medium.edge_distance);
        o.f(p + ".second_medium.height", d.second_medium.height);
    } else {
        o.none(p + ".second_medium");
    }
    o.b(p + ".ground_plane_flag", d.ground_plane_flag);
    o.b(p + ".ground_plane_interpolates", d.ground_plane_interpolates);
    o.b(p + ".quiet", d.quiet);
    if (d.has_reduced_field) {
        o.i(p + ".reduced_field", d.reduced_field);
    } else {
        o.none(p + ".reduced_field");
    }
    o.none(p + ".model");
    o.none(p + ".structure");
}

void dump_point_list(Out &o, const std::string &p, const double *v, const char *kind) {
    o.seq(p, kind, 3);
    for (std::size_t k = 0; k < 3; k++) o.f(at(p, k), v[k]);
}

void dump_structure(Out &o, const std::string &q, const Geometry &g) {
    o.seq(q + ".wires", "list", g.wires.size());
    for (std::size_t k = 0; k < g.wires.size(); k++) {
        const GeometryWire &w = g.wires[k];
        std::string r = at(q + ".wires", k);
        o.cls(r, "FlatWire");
        o.i(r + ".tag", w.tag);
        o.i(r + ".n_seg", w.n_seg);
        dump_point_list(o, r + ".p1", w.p1, "list");
        dump_point_list(o, r + ".p2", w.p2, "list");
        o.f(r + ".radius", w.radius);
    }
    o.seq(q + ".pieces", "list", g.pieces.size());
    for (std::size_t k = 0; k < g.pieces.size(); k++) {
        const GeometryPiece &pc = g.pieces[k];
        std::string r = at(q + ".pieces", k);
        o.cls(r, "Piece");
        o.i(r + ".wire", pc.wire);
        o.i(r + ".first_seg", pc.first_seg);
        o.i(r + ".n_seg", pc.n_seg);
        dump_point_list(o, r + ".p1", pc.p1, "tuple");
        dump_point_list(o, r + ".p2", pc.p2, "tuple");
    }
    o.seq(q + ".pieces_of_wire", "list", g.pieces_of_wire.size());
    for (std::size_t k = 0; k < g.pieces_of_wire.size(); k++) {
        const auto &v = g.pieces_of_wire[k];
        o.seq(at(q + ".pieces_of_wire", k), "list", v.size());
        for (std::size_t j = 0; j < v.size(); j++) o.i(at(at(q + ".pieces_of_wire", k), j), v[j]);
    }
    o.b(q + ".ground_plane_flag", g.ground_plane_flag);
    o.b(q + ".ground_plane_interpolates", g.ground_plane_interpolates);
    if (g.has_symmetry) {
        o.cls(q + ".symmetry", "Symmetry");
        o.i(q + ".symmetry.cell_wires", g.cell_wires);
        o.i(q + ".symmetry.cell_segments", g.cell_segments);
    } else {
        o.none(q + ".symmetry");
    }
}

void dump_structure_seam(Out &o, const std::string &p, const StructureSeam &s) {
    o.str(p + ".deck_text", nec5::latin1_to_utf8(s.deck_text));
    o.str(p + ".echo_text", nec5::latin1_to_utf8(s.echo_text));
    o.b(p + ".closing", s.closing);
    switch (s.kind) {
        case StructureSeam::refused:
            o.line(p + " = refused " + nec5::dump_hex(s.message));
            return;
        case StructureSeam::raised:
            o.line(p + " ! " + nec5::error_kind_name(s.error_kind) + " " + nec5::dump_hex(s.message));
            return;
        case StructureSeam::declined:
            o.line(p + " ? declined " + nec5::dump_hex(s.message));
            return;
        case StructureSeam::served:
            break;
    }
    o.line(p + " = served");
    dump_portal(o, p + ".deck", s.deck);
    dump_structure(o, p + ".structure", s.deck.structure);
    o.seq(p + ".echo_at", "list", s.echo_at.size());
    for (std::size_t k = 0; k < s.echo_at.size(); k++) {
        if (s.echo_at[k] < 0) {
            o.none(at(p + ".echo_at", k));
        } else {
            o.i(at(p + ".echo_at", k), s.echo_at[k]);
        }
    }
    o.line(p + ".further : mapping " + std::to_string(s.further.size()));
    for (std::size_t k = 0; k < s.further.size(); k++) {
        std::string r = p + ".further{" + std::to_string(k) + "}";
        o.i(r + ".key", s.further[k].first);
        const auto &v = s.further[k].second;
        o.seq(r + ".value", "list", v.size());
        for (std::size_t j = 0; j < v.size(); j++) {
            std::string t = at(r + ".value", j);
            o.seq(t, "tuple", 2);
            o.i(at(t, 0), v[j].first);
            dump_card(o, at(t, 1), v[j].second);
        }
    }
    o.seq(p + ".plan", "list", s.plan.size());
    for (std::size_t k = 0; k < s.plan.size(); k++) o.i(at(p + ".plan", k), s.plan[k]);
}

}  // namespace

std::string portal_duplicate_wire_refusal(const Geometry &g) { return duplicate_wire_refusal(g, true); }

Seam seam(const std::string &text, const std::string &basis, bool refuse_duplicates) {
    if (basis != "sinusoidal" && basis != "bs2" && basis != "sg")
        throw Declined("basis '" + basis + "' is not one this copy of the NEC-4.2 seam serves");
    Seam out;
    out.basis = basis;
    std::vector<nec5::Structure> structures;
    if (!nec5::split_structures(text, structures)) {
        out.chained = false;
        out.structures.push_back(structure_seam(text, text, true, basis, refuse_duplicates));
        return out;
    }
    out.chained = true;
    for (std::size_t k = 0; k < structures.size(); k++) {
        bool last = k + 1 == structures.size() && !structures[k].ends_on_nx();
        StructureSeam s = structure_seam(structures[k].deck_text(), structures[k].echo_text(), last, basis,
                                         refuse_duplicates);
        bool go_on = s.kind == StructureSeam::served;
        out.structures.push_back(s);
        if (!go_on) break;
    }
    return out;
}

PortalDeck parse_portal_deck(const std::string &latin1_text, Dialect dialect) {
    return parse_deck(latin1_text, dialect);
}

std::string dump_seam(const std::string &text, const std::string &basis) {
    Out o;
    o.line("seam = basis " + nec5::dump_hex(basis));
    Seam s;
    try {
        s = seam(text, basis);
    } catch (const ParseError &e) {
        o.line(std::string("seam ! ") + nec5::error_kind_name(e.kind) + " " + nec5::dump_hex(e.message));
        return o.s;
    } catch (const Declined &e) {
        o.line(std::string("seam ? declined ") + nec5::dump_hex(e.what()));
        return o.s;
    }
    o.b("seam.chained", s.chained);
    // The Python side announces every structure, then stops after the first
    // that does not serve; so does this.
    std::size_t total = s.structures.size();
    if (s.chained) {
        std::vector<nec5::Structure> all;
        nec5::split_structures(text, all);
        total = all.size();
    }
    o.seq("seam.structures", "list", total);
    for (std::size_t k = 0; k < s.structures.size(); k++)
        dump_structure_seam(o, "seam.structures[" + std::to_string(k) + "]", s.structures[k]);
    return o.s;
}

}  // namespace nec4
}  // namespace mw
