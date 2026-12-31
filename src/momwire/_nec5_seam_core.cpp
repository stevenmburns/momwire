// The NEC-5 seam's structure half, for any basis -- see `_nec5_seam_core.h`.
// Each function names the Python it is a copy of (`eznec/_serve.py` unless
// said otherwise); its sentences are that Python's, byte for byte, and so is
// the order in which it asks its questions. What a basis decides is its
// `SeamEngine`'s (razor2p: `_nec5_razor_seam_core.cpp`).
#include "_nec5_seam_core.h"
#include "_py_text.h"

// MSVC builds every TU /fp:fast (setup.py); this one replays numpy's and
// Python's elementwise arithmetic one IEEE operation at a time (the node
// grid, the tolerances, the lengths), so it asks for precise semantics.
#if defined(_MSC_VER)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <unordered_map>

namespace mw {
namespace nec5 {

namespace {

// --- the sentences (`_serve._REFUSE_*`) --------------------------------------

const char *const REFUSE_NO_EX = "this deck carries no EX card - nothing drives the structure";
const char *const REFUSE_NO_FR =
    "this deck carries no FR card - there is no frequency to solve at";
const char *const REFUSE_NO_REQUEST =
    "this deck asks for nothing: it carries neither an RP nor an XQ card, so there is no run "
    "to report";
const char *const REFUSE_RP_RANGE =
    "RP 0 with a negative range field is not served at this seam: the range form (RFLD > 0, "
    "momwire#1230) is served, and what the engine does with a negative distance has never "
    "been observed";

const char *const REFUSE_MIXED_ORDER =
    "this deck writes an NT card before a TL card; a mixed NETWORK DATA table is served in the "
    "order every captured mixed deck writes it - every TL card, then every NT card, one "
    "sub-table each - and no captured printout says which sub-table an interleaved deck heads "
    "with, or which order its STRUCTURE EXCITATION DATA connection points print in";

std::string refuse_zero_length_line(const std::string &first, const std::string &second) {
    return "a TL card between " + first + " and " + second +
           " writes no length and the two nodes are the same point, so there is no distance for "
           "NEC's zero-length rule to resolve it to";
}

std::string refuse_mixed_drive_kinds(long long count, long long voltages, long long currents,
                                     const std::string &at, const std::string &why) {
    return "this deck carries " + std::to_string(count) + " EX cards writing BOTH kinds - " +
           std::to_string(voltages) + " EX 0 (a set voltage) and " + std::to_string(currents) +
           " EX 4 (a set current) - and the EX 0 at " + at + " " + why +
           "; a mixed drive is served only where every EX 0 is one of EZNEC's 1e-10 V load "
           "probes at a load's own node (momwire#1110), because a probe that small moves "
           "nothing the printout can show, and a GENUINE mixed drive - a real generator "
           "voltage beside a set current - has no printed row anywhere to be gated against";
}

std::string refuse_duplicate_ex(const std::string &at) {
    return "two EX cards address " + at +
           " and at least one of them is an EX 4 (a set current); one node is one port, so the "
           "second card is a second generator in series across the same gap - set VOLTAGES "
           "there are served, driving the gap with their sum, but NEC-5 itself refuses a "
           "voltage and a current source on one segment, and this seam will not decide how two "
           "set currents share one path";
}

std::string refuse_two_drives_one_port(const std::string &first, const std::string &second,
                                      const std::string &why) {
    return first + " and " + second +
           " are the two sides of ONE cut and an EX card drives each; the antenna presents a "
           "single port to both, and set voltages there are served as generators in series "
           "across it, as NEC-5 answers them - but " + why;
}

const char *const TWO_DRIVES_WITH_A_CURRENT =
    "an EX 4 among them makes the set currents one boundary condition written twice, and this "
    "seam will not decide which of them wins (NEC-5 prints NaN for two EX 4 there)";

std::string two_drives_at_a_network(const std::string &at, const std::string &card) {
    return at + " is also an end of " + card +
           ", so it is a network CONNECTION POINT, and no printout says how a series pair across "
           "one cut meets a network there";
}

std::string refuse_unpinned_phantom(const std::string &card, const std::string &at,
                                    const std::string &tag) {
    return card + " ends at " + at + " on GW " + tag +
           ", EZNEC's parked circuit wire, and no LD card pins that node; a deck EZNEC writes "
           "for an engine run pins a parked node only one network card reaches (LD 4 ... "
           "1.E+10 for an open), so this one was edited by hand or saved as .nec. Unpinned, the "
           "answer depends on reading the parked wire as a wire (NEC-5 solves it as a few "
           "millimetres of metal, about 1 % on momwire#1314's open-stub deck) or as a circuit "
           "node (what EZNEC means) - add the LD 4 pin EZNEC writes";
}

std::string refuse_buried_no_medium(const std::string &tag, double zmin, bool gd) {
    const char *card = gd ? "GD" : "GN 1";
    const char *why =
        gd ? "the MININEC-type ground solves its currents over a PERFECT image and spends its "
             "medium entirely on the far field, so below the plane there is a perfect "
             "conductor here too"
           : "the field inside a perfect conductor is identically zero, so a wire there is not "
             "buried, it is shorted out";
    return "wire " + tag + " runs below the ground plane (min z = " + format_g(zmin) +
           " m) under a " + card + " card, which has no lower medium to put it in: " + why +
           ". A buried wire is served under GN 0 / GN 2, where the half-space below the "
           "interface is a real medium with a wavenumber of its own - write the finite-ground "
           "card, raise the wire to the surface, or model in free space (GN -1)";
}

std::string refuse_ge_buried(const std::string &tag, double zmin, const std::string &ge) {
    return "wire " + tag + " runs below the ground plane (min z = " + format_g(zmin) +
           " m) on a deck whose GE card says GE " + ge + "; GE " + ge +
           " declares a structure on or above the ground, and a structure with buried wires is "
           "written with GE -1 - write GE -1, or raise the wire to the surface";
}

std::string refuse_bent_below(const std::string &tag) {
    return "wire " + tag +
           " is a GA arc or GH helix that reaches below the ground plane; this engine serves a "
           "buried wire, and a wire crossing the plane, as straight GW cards, so write that part "
           "of it as GW cards (momwire#1669)";
}

std::string refuse_in_plane_wire(const std::string &tag) {
    return "wire " + tag +
           " lies in the ground plane (both ends at z = 0) - a horizontal wire IN a conducting "
           "interface is degenerate - raise it above the plane, or stand a wire END on the "
           "plane instead (ground contact is served)";
}

// The seam's own refusals and declines, thrown out of `prepare` (and an
// engine's hooks) and caught by `run_one` (the Python seam's `ServeRefusal`,
// and a decline); and an exception Python's `_prepare` / the solver's
// constructor raises at this point (not a ServeRefusal), which `_shell`'s
// INTERNAL ERROR printout reports.
using Refusal = SeamRefusal;
using Declined = SeamDeclined;
using Raised = SeamRaised;

// `Nec5Node.written` and the "tag,node" spelling every sentence uses.
std::string written(const Node &n) { return n.node.is_zero() ? std::string("-1") : n.node.str(); }
std::string at_of(const Node &n) { return n.tag.str() + "," + written(n); }

bool same_node(const Node &a, const Node &b) { return a.tag == b.tag && a.node == b.node; }
struct PairLess {
    bool operator()(const std::pair<Int, long long> &a, const std::pair<Int, long long> &b) const {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    }
};
struct NodeLess {
    bool operator()(const Node &a, const Node &b) const {
        if (a.tag != b.tag) return a.tag < b.tag;
        return a.node < b.node;
    }
};

// `_ground_spec.segment_touch_tols` of one two-point polyline (equal, bit
// for bit, to `ground_touch_tol` of it): 1e-6 of its length.
double touch_tol(const double *a, const double *b) {
    const double dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
    const double length = std::sqrt((dx * dx + dy * dy) + dz * dz);
    return 1e-6 * std::max(length, 1e-30);
}

// `_vec3.norm3(b - a)`.
double norm3_diff(const double *b, const double *a) {
    const double dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
    return std::sqrt((dx * dx + dy * dy) + dz * dz);
}

bool finite3(const double *p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

// --- the ladder (`refusal` and its rungs) ------------------------------------

// `abs(source.drive)`: CPython's complex abs (`_Py_c_abs`), which is libm's
// hypot on finite parts; an infinite part is inf, else a NaN part is NaN.
// Overflow (Python raises OverflowError there) declines.
double complex_abs(double re, double im) {
    if (std::isinf(re) || std::isinf(im)) return std::numeric_limits<double>::infinity();
    if (std::isnan(re) || std::isnan(im)) return std::numeric_limits<double>::quiet_NaN();
    const double h = std::hypot(re, im);
    if (!std::isfinite(h)) throw Declined{"drive-magnitude-overflow"};
    return h;
}

// `_network_card_name`: "the NT card between 5,1 and 1,34".
std::string network_card_name(const char *mnemonic, const Node &a, const Node &b) {
    return std::string("the ") + mnemonic + " card between " + at_of(a) + " and " + at_of(b);
}

// `_network_points`: every TL/NT end, the first card naming each (`setdefault`).
std::vector<std::pair<Node, std::string>> network_points(const Deck &d) {
    std::vector<std::pair<Node, std::string>> network;
    const auto claim = [&](const Node &at, const std::string &name) {
        for (const auto &kv : network)
            if (same_node(kv.first, at)) return;
        network.emplace_back(at, name);
    };
    for (const TransmissionLine &t : d.transmission_lines)
        for (const Node &at : {t.end_a, t.end_b}) claim(at, network_card_name("TL", t.end_a, t.end_b));
    for (const Network &n : d.networks)
        for (const Node &at : {n.end_a, n.end_b}) claim(at, network_card_name("NT", n.end_a, n.end_b));
    return network;
}

// `_load_probe_refusal`.
std::string load_probe_refusal(const Deck &d) {
    std::vector<Node> loaded;
    for (const Load &l : d.loads) loaded.push_back(l.at);
    long long voltages = 0;
    for (const Source &s : d.sources)
        if (s.kind.is_zero()) voltages++;
    const long long count = static_cast<long long>(d.sources.size());
    for (const Source &s : d.sources) {
        if (!s.kind.is_zero()) continue;
        const std::string at = at_of(s.at);
        std::string why;
        const double v = complex_abs(s.drive_re, s.drive_im);
        if (v > PROBE_VOLTS) {
            why = "sets " + format_g(v) + " V, which is a generator rather than a probe";
        } else {
            bool is_loaded = false;
            for (const Node &n : loaded)
                if (same_node(n, s.at)) is_loaded = true;
            if (!is_loaded) why = "sits at a node no LD card loads, so it reads no load current";
        }
        if (!why.empty())
            return refuse_mixed_drive_kinds(count, voltages, count - voltages, at, why);
    }
    return "";
}

// The deck's text back in latin-1 (the reader keeps it as UTF-8 of latin-1).
std::string utf8_to_latin1(const std::string &u) {
    std::string out;
    for (std::size_t i = 0; i < u.size(); i++) {
        const unsigned char c = static_cast<unsigned char>(u[i]);
        if (c < 0x80) {
            out += static_cast<char>(c);
        } else if ((c & 0xE0) == 0xC0 && i + 1 < u.size() && c <= 0xC3) {
            out += static_cast<char>(((c & 0x1F) << 6) | (static_cast<unsigned char>(u[i + 1]) & 0x3F));
            i++;
        } else {
            throw Declined{"source-text-encoding"};
        }
    }
    return out;
}

// `_interleaves_networks`: an NT card written before the deck's last TL card.
bool interleaves_networks(const Deck &d) {
    std::vector<int> kinds;  // 0 TL, 1 NT
    try {
        for (const std::string &line : latin1_splitlines(utf8_to_latin1(d.source_text))) {
            Card card;
            if (!read_card(line, card)) continue;
            if (card.mnemonic == "TL") kinds.push_back(0);
            if (card.mnemonic == "NT") kinds.push_back(1);
        }
    } catch (const ParseError &) {
        throw Declined{"network-card-order"};  // `tokenize` raises: Python's escape
    }
    long long first_nt = -1, last_tl = -1;
    for (std::size_t i = 0; i < kinds.size(); i++) {
        if (kinds[i] == 1 && first_nt < 0) first_nt = static_cast<long long>(i);
        if (kinds[i] == 0) last_tl = static_cast<long long>(i);
    }
    if (first_nt < 0 || last_tl < 0) return false;
    return first_nt < last_tl;
}

// `_drive_refusal`.
std::string drive_refusal(const Deck &d) {
    if (d.sources.size() == 1) return "";
    long long voltages = 0;
    for (const Source &s : d.sources)
        if (s.kind.is_zero()) voltages++;
    if (voltages != 0 && voltages != static_cast<long long>(d.sources.size())) {
        std::string mixed = load_probe_refusal(d);
        if (!mixed.empty()) return mixed;
    }
    // A repeated address is served when every card at it is an EX 0:
    // generators in series across one gap (`_drive_refusal` has the oracle
    // evidence, and `_multi_drive_state` the split at a TL/NT end). An EX 4
    // at it stays refused.
    std::map<Node, bool, NodeLess> seen;  // address -> its first card is an EX 0
    for (const Source &s : d.sources) {
        auto it = seen.find(s.at);
        if (it != seen.end() && !(it->second && s.kind.is_zero())) return refuse_duplicate_ex(at_of(s.at));
        seen.emplace(s.at, s.kind.is_zero());
    }
    return "";
}

// `_geometry_refusal` over GN 1 or a bare GD (free space is exempt, and a
// Sommerfeld ground declines before the ladder). It reads `_span_table`: a
// card crossing z = 0 is its two halves, and its BELOW half is a buried wire
// with no medium under either card -- the first span that refuses names the
// sentence, as the Python's argmax does. The crossing point itself is not
// needed: the above half reaches no lower than z = 0 and no nearer the plane
// than its own end, so it never refuses, and the below half's lowest point is
// the card's own end. Its tolerance is its own, never larger than the card's
// (a half is no longer than its card), so the card's says "below" for both
// unless the end sits within an ulp of the line, which declines.
// `cos_sin_deg` / `grid_points` (the printout core walks the same grid for
// the rows; this copy is the refusal's, `_grid_points` shared by both in
// Python): X fastest, then Y, then Z, or (R, theta, phi) placed exactly on
// the axes through CPython's float `divmod`.
void py_divmod(double vx, double wx, double &floordiv, double &mod) {
    mod = std::fmod(vx, wx);
    double div = (vx - mod) / wx;
    if (mod != 0.0) {
        if ((wx < 0) != (mod < 0)) {
            mod += wx;
            div -= 1.0;
        }
    } else {
        mod = std::copysign(0.0, wx);
    }
    if (div != 0.0) {
        floordiv = std::floor(div);
        if (div - floordiv > 0.5) floordiv += 1.0;
    } else {
        floordiv = std::copysign(0.0, vx / wx);
    }
}

void cos_sin_deg(double a, double &c, double &s) {
    double quarter, rest;
    py_divmod(a, 90.0, quarter, rest);
    if (rest == 0.0) {
        long long q = static_cast<long long>(quarter) % 4;
        if (q < 0) q += 4;
        static const double table[4][2] = {{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}};
        c = table[q][0];
        s = table[q][1];
        return;
    }
    const double rad = a * (3.141592653589793 / 180.0);
    c = std::cos(rad);
    s = std::sin(rad);
}

std::vector<double> near_grid(const Request &rq) {
    for (int i = 0; i < 3; i++)
        if (!rq.counts[i].fits_i64()) throw Declined{"near-field-count"};
    if (!rq.coordinates.fits_i64() || (rq.coordinates.i64() != 0 && rq.coordinates.i64() != 1))
        throw Declined{"near-field-coordinates"};
    const long long nx = rq.counts[0].i64(), ny = rq.counts[1].i64(), nz = rq.counts[2].i64();
    if (nx < 0 || ny < 0 || nz < 0 || nx * ny * nz > 10000000) throw Declined{"near-field-count"};
    std::vector<double> out;
    for (long long iz = 0; iz < nz; iz++)
        for (long long iy = 0; iy < ny; iy++)
            for (long long ix = 0; ix < nx; ix++) {
                const double idx[3] = {static_cast<double>(ix), static_cast<double>(iy), static_cast<double>(iz)};
                double v[3];
                for (int c = 0; c < 3; c++) v[c] = rq.origin[c] + idx[c] * rq.step[c];
                if (rq.coordinates.i64() == 0) {
                    out.insert(out.end(), v, v + 3);
                } else {
                    double ct, st, cp, sp;
                    cos_sin_deg(v[1], ct, st);
                    cos_sin_deg(v[2], cp, sp);
                    out.push_back((v[0] * st) * cp);
                    out.push_back((v[0] * st) * sp);
                    out.push_back(v[0] * ct);
                }
            }
    return out;
}

// `_near_field_refusal` over a finite ground (`near_point_refusal`): a point
// below the interface first, then a point ON a wire end standing in the
// plane (the solver's own per-wire tolerance).
std::string near_field_refusal(const Deck &d, const Request &rq) {
    const std::string card = rq.magnetic ? "NH (near magnetic field)" : "NE (near electric field)";
    const std::vector<double> pts = near_grid(rq);
    const auto where = [&](const double *pt) {
        return "(" + format_g(pt[0]) + ", " + format_g(pt[1]) + ", " + format_g(pt[2]) + ")";
    };
    // A point in the soil (momwire#1653): served over GN 0 / GN 2 (the
    // transmitted readout, `_near_buried_core.cpp`), refused by name under a
    // bare GD.
    for (std::size_t q = 0; q < pts.size() / 3; q++)
        if (pts[3 * q + 2] < 0.0 && d.ground.kind == Ground::mininec) {
            return card + " asks for the field at " + where(&pts[3 * q]) +
                   " metres, which is below "
                   "this deck's GD ground. A GD deck's currents are solved over a perfect "
                   "image of the structure, which puts no field in the soil at all, while "
                   "its near field is read in the medium; this engine has no measured "
                   "reading of a point in the soil under that ground, so it will not print "
                   "one. Every point at or above z = 0 is served, and so is a point in the "
                   "soil under a Sommerfeld ground (GN 0 or GN 2) - on a spherical (NE 1) "
                   "grid, keep theta (from the zenith) between -90 and 90 degrees";
        }
    struct Contact {
        std::size_t wire;
        const double *end;
        double tol;
    };
    std::vector<Contact> contacts;
    for (std::size_t i = 0; i < d.wires.size(); i++) {
        const Wire &w = d.wires[i];
        const double tol = touch_tol(w.end1, w.end2);
        for (const double *end : {w.end1, w.end2})
            if (std::fabs(end[2] - 0.0) <= tol) contacts.push_back(Contact{i, end, tol});
    }
    for (std::size_t q = 0; q < pts.size() / 3; q++)
        for (const Contact &c : contacts)
            if (norm3_diff(&pts[3 * q], c.end) <= c.tol) {
                const std::string tag = d.wires[c.wire].tag.str();
                return card + " asks for the field at " + where(&pts[3 * q]) +
                       " metres, which is "
                       "where wire " + tag + " stands on this deck's finite ground - and the field AT a "
                       "contact-fed wire's base over a finite ground is singular. The image "
                       "cancels the base node's charge only by 2/(1+epsilon), so a finite "
                       "residual charge sits exactly at the observation point and the composed "
                       "field there grows without bound as the solved current is resampled - 36.6 "
                       "V/m at one sample per element, 1230 V/m at sixty-four. The engine's own "
                       "printed cell is its discretization's regularization of that same "
                       "singularity and sits INSIDE that ladder rather than at the end of it, so "
                       "this seam will not print a number that is an artifact of a sampling "
                       "constant. The same deck's FAR field, its currents, its charges and its "
                       "impedance are all served, and the near "
                       "field is served at every point off the contact - move the " + card +
                       " card's observation point off wire " + tag + "'s base";
            }
    return "";
}

NodeKey node_key(const double *p);
void grid_point(const Wire &w, long long n, long long k, double *out);

// --- the plane crossings and the spans (momwire#1281, #1512 B1) -------------

// `_has_interface`: a ground card that puts a plane at z = 0.
bool has_interface(const Deck &d) { return d.ground.kind != Ground::free_space; }

// `crossings_add`: where a card crossing the plane meets it, on its own
// tolerance: at a node within it of z = 0 (the first such), else inside the
// segment whose ends straddle z = 0, at `a + (b - a) * t`, t = za / (za - zb).
PlaneCrossing crossing_of(const Wire &w, double tol) {
    if (!w.segment_count.fits_i64()) throw Declined{"segment-count"};
    const long long n = w.segment_count.i64();
    if (n < 1 || n > MAX_SEGMENTS) throw Declined{"segment-count"};
    PlaneCrossing c;
    c.tag = w.tag;
    std::vector<double> z(static_cast<size_t>(n + 1));
    double pt[3];
    for (long long k = 0; k <= n; k++) {
        grid_point(w, n, k, pt);
        z[static_cast<size_t>(k)] = pt[2];
    }
    for (long long k = 0; k <= n; k++)
        if (std::fabs(z[static_cast<size_t>(k)]) <= tol) {
            grid_point(w, n, k, pt);
            c.point[0] = pt[0];
            c.point[1] = pt[1];
            c.point[2] = 0.0;
            c.node = k;
            return c;
        }
    const double za = w.end1[2], zb = w.end2[2];
    const double t = za / (za - zb);
    for (int q = 0; q < 2; q++) c.point[q] = w.end1[q] + (w.end2[q] - w.end1[q]) * t;
    c.point[2] = 0.0;
    for (long long k = 0; k < n; k++)
        if ((z[static_cast<size_t>(k)] < 0.0) != (z[static_cast<size_t>(k + 1)] < 0.0)) {
            c.segment = k;
            return c;
        }
    throw std::logic_error("a crossing card with no straddling segment");
}

}  // namespace

// `_plane_crossings`: every card whose ends lie STRICTLY on opposite sides
// of the plane, on its own tolerance, in deck order.
std::vector<PlaneCrossing> plane_crossings(const Deck &d) {
    std::vector<PlaneCrossing> out;
    if (!has_interface(d)) return out;
    for (const Wire &w : d.wires) {
        // a bent wire (GA, GH: momwire#1669) is never split at the plane: one
        // reaching below it is refused by name in `geometry_refusal`
        if (!w.path.empty()) continue;
        const double tol = touch_tol(w.end1, w.end2);
        const double za = w.end1[2], zb = w.end2[2];
        if ((za < -tol && zb > tol) || (za > tol && zb < -tol)) out.push_back(crossing_of(w, tol));
    }
    return out;
}

const PlaneCrossing *crossing_for(const std::vector<PlaneCrossing> &cs, const Int &tag) {
    for (const PlaneCrossing &c : cs)
        if (c.tag == tag) return &c;
    return nullptr;
}

// `_span_table`: the conductors the SOLVE sees -- each card, a crossing card
// as its two halves meeting at the crossing point -- with each span's own
// tolerance.
std::vector<Span> span_table(const Deck &d) {
    const std::vector<PlaneCrossing> cs = plane_crossings(d);
    std::vector<Span> out;
    for (const Wire &w : d.wires) {
        const PlaneCrossing *c = cs.empty() ? nullptr : crossing_for(cs, w.tag);
        auto add = [&](const double *a, const double *b) {
            Span s;
            s.tag = w.tag;
            std::copy(a, a + 3, s.a);
            std::copy(b, b + 3, s.b);
            s.tol = touch_tol(a, b);
            out.push_back(s);
        };
        if (!w.path.empty()) {
            // a bent wire's spans are its elements (momwire#1669)
            for (size_t k = 0; k + 1 < w.path.size(); k++) add(w.path[k].data(), w.path[k + 1].data());
        } else if (c == nullptr) {
            add(w.end1, w.end2);
        } else {
            add(w.end1, c->point);
            add(c->point, w.end2);
        }
    }
    return out;
}

// `_crossing_nodes`: the plane nodes a buried span ENDS on, less a node only
// that one span end reaches (a buried wire's free end, momwire#2222).
std::set<NodeKey> crossing_nodes(const Deck &d) {
    std::set<NodeKey> nodes;
    if (!has_interface(d)) return nodes;
    const auto spans = span_table(d);
    for (const Span &s : spans) {
        if (!(std::min(s.a[2], s.b[2]) < -s.tol)) continue;
        for (const double *e : {s.a, s.b})
            if (std::fabs(e[2]) <= s.tol) nodes.insert(node_key(e));
    }
    if (nodes.empty()) return nodes;
    std::map<NodeKey, int> reached;
    for (const Span &s : spans)
        for (const double *e : {s.a, s.b}) {
            const NodeKey k = node_key(e);
            if (nodes.count(k)) reached[k]++;
        }
    std::set<NodeKey> out;
    for (const NodeKey &k : nodes)
        if (reached[k] >= 2) out.insert(k);
    return out;
}

double ground_touch_tol(const double *a, const double *b) { return touch_tol(a, b); }

// `_has_buried_wire`: any span reaching STRICTLY below the plane.
bool has_buried_wire(const Deck &d) {
    if (!has_interface(d)) return false;
    for (const Span &s : span_table(d))
        if (std::min(s.a[2], s.b[2]) < -s.tol) return true;
    return false;
}

namespace {

const char *const REFUSE_BURIED_WITH_CONTACT_TAIL =
    " is buried "
    "below it, and that COMBINATION is not served though each half is. "
    "momwire continues a contact wire's current into the ground as a scaled "
    "IMAGE, which works only because nothing is ever inside the ground to "
    "look at it - and a buried wire is exactly that. What a buried wire "
    "should see is the contact current spreading in the lower medium - a "
    "real soil current this deck has no conductor for. momwire#524 phase 2 "
    "measured every consistent spelling of the missing physics against "
    "engine prints for these decks, and those prints have since been "
    "withdrawn as a reference (momwire#929): they were captured with the "
    "ground card's two fields written in the wrong order (antennaknobs#1025), and this deck "
    "class has no documented spelling at all - the flag that serves buried "
    "wires leaves a conductor ENDING on the interface without a basis "
    "function there, and the flag that bonds such an end is documented as "
    "not usable when wires are buried. The ~3 ohm / ~6 ohm residual and the "
    "point-electrode reading drawn from it were therefore measured against "
    "a combination the engine does not document. The refusal stands on "
    "momwire's own physics and is unchanged: this deck has no conductor for "
    "the spreading current, so no honest serve of the class exists in "
    "either convention. Respell the radial - or the whole screen "
    "of them - to RISE to the surface and join the monopole at z = 0 "
    "(momwire's native API serves that crossing junction for one above "
    "wire over N below wires, buried-hub spelling included), raise the "
    "above-ground wire clear of z = 0 (an elevated feed over a buried "
    "counterpoise is served), or model the buried structure alone";

// `_wire_shape_refusal` (momwire#2099): the first wire whose radius is not
// above zero, or whose ends (a bent wire's edges, one by one) coincide to
// within the solver's own 1e-15 floor, in Python's words.
std::string wire_shape_refusal(const Deck &d) {
    for (const Wire &w : d.wires) {
        if (!(w.radius > 0.0)) {
            return "wire " + w.tag.str() +
                   " has no radius to speak of: a wire's radius (GW field 8) must be greater than "
                   "zero, and this deck writes " +
                   (w.radius == 0.0 ? std::string("0") : ::mw::pytext::py_format_g(w.radius, 6));
        }
        std::vector<std::array<double, 3>> pts;
        if (w.path.empty()) {
            pts.push_back({w.end1[0], w.end1[1], w.end1[2]});
            pts.push_back({w.end2[0], w.end2[1], w.end2[2]});
        } else {
            pts = w.path;
        }
        for (std::size_t i = 0; i + 1 < pts.size(); i++) {
            double s = 0.0;
            for (int k = 0; k < 3; k++) {
                const double q = pts[i + 1][k] - pts[i][k];
                s += q * q;
            }
            if (std::sqrt(s) < 1e-15)
                return "wire " + w.tag.str() +
                       " has zero length: its two ends are the same point, so there is no conductor "
                       "to mesh - give the GW card two different end points, or delete the wire";
        }
    }
    return "";
}

// `_geometry_refusal`, over the spans: the first span refusing (buried with
// no lower medium under GN 1 / GD, or in the plane), then over GN 0 / GN 2 a
// buried span on a deck that also stands an above span's END in the plane
// that is not a crossing node.
std::string geometry_refusal(const Deck &d) {
    {
        const std::string shape = wire_shape_refusal(d);
        if (!shape.empty()) return shape;
    }
    if (!has_interface(d)) return "";
    for (const Wire &w : d.wires) {
        if (w.path.empty()) continue;
        double zmin = w.path[0][2];
        for (const auto &q : w.path) zmin = std::min(zmin, q[2]);
        if (zmin < -polyline_touch_tol(w.path[0].data(), static_cast<long long>(w.path.size())))
            return refuse_bent_below(w.tag.str());
    }
    const bool sommerfeld = d.ground.kind == Ground::sommerfeld;
    const bool gd = d.ground.kind == Ground::mininec;
    const std::vector<Span> spans = span_table(d);
    if (sommerfeld && d.ge_flag != Int(-1))
        for (const Span &s : spans) {
            const double zmin = std::min(s.a[2], s.b[2]);
            if (zmin < -s.tol) return refuse_ge_buried(s.tag.str(), zmin, d.ge_flag.str());
        }
    for (const Span &s : spans) {
        const double z0 = s.a[2], z1 = s.b[2];
        const double zmin = std::min(z0, z1);
        const bool below = zmin < -s.tol;
        const bool in_plane = !below && std::fabs(z0) <= s.tol && std::fabs(z1) <= s.tol;
        if (sommerfeld ? in_plane : (below || in_plane)) {
            if (below) return refuse_buried_no_medium(s.tag.str(), zmin, gd);
            return refuse_in_plane_wire(s.tag.str());
        }
    }
    const Span *buried = nullptr;
    for (const Span &s : spans)
        if (std::max(s.a[2], s.b[2]) < -s.tol) {
            buried = &s;
            break;
        }
    if (buried != nullptr) {
        const std::set<NodeKey> cnodes = crossing_nodes(d);
        for (const Span &s : spans) {
            if (std::max(s.a[2], s.b[2]) <= s.tol) continue;
            // `contact_ends([pl], 0.0)`, sorted: the end before the start
            for (const double *e : {s.b, s.a})
                if (std::fabs(e[2] - 0.0) <= s.tol && !cnodes.count(node_key(e)))
                    return "wire " + s.tag.str() + " stands an END in the ground plane and wire " +
                           buried->tag.str() + REFUSE_BURIED_WITH_CONTACT_TAIL;
        }
    }
    // `_REFUSE_GE_CONTACT` (momwire#1457): under GE 0 or GE -1 an end in the
    // plane that no buried wire continues is no contact on NEC-5
    if (d.ge_flag == Int(0) || d.ge_flag == Int(-1)) {
        const std::set<NodeKey> cnodes = crossing_nodes(d);
        for (const Span &s : spans) {
            if (std::min(s.a[2], s.b[2]) < -s.tol) continue;
            for (const double *e : {s.b, s.a})
                if (std::fabs(e[2] - 0.0) <= s.tol && !cnodes.count(node_key(e)))
                    return "wire " + s.tag.str() + " stands an END in the ground plane on a deck whose GE "
                           "card says GE " + d.ge_flag.str() + "; NEC-5 leaves that end unconnected to the "
                           "ground under GE " + d.ge_flag.str() + " (momwire#1457), and this engine serves "
                           "the connected (GE 1) contact only - write GE 1, or lift the wire clear of the "
                           "plane";
        }
    }
    return "";
}

}  // namespace

std::string scope_refusal(const Deck &d, std::string &declined) {
    declined.clear();
    try {
        // A GA / GH / GM / GX past the node grid's reach (`kMaxGeometry`):
        // the reader stopped building it.
        if (d.geometry_too_large) throw Declined{"segment-count"};
        if (!d.transmission_lines.empty() && !d.networks.empty() && interleaves_networks(d))
            return REFUSE_MIXED_ORDER;
        if (d.sources.empty()) return REFUSE_NO_EX;
        std::string drive = drive_refusal(d);
        if (!drive.empty()) return drive;
        if (!d.has_frequency || d.frequency_mhz <= 0.0) return REFUSE_NO_FR;
        if (!std::isfinite(d.frequency_mhz)) throw Declined{"non-finite-frequency"};
        // A GW's own non-finite field is the reader's refusal; one a GS or
        // GM made declines, over a ground here (the geometry checks read the
        // coordinates) and in free space in `structure_of`.
        if (d.ground.kind != Ground::free_space)
            for (const Wire &w : d.wires)
                if (!finite3(w.end1) || !finite3(w.end2)) throw Declined{"non-finite-geometry"};
        std::string geometry = geometry_refusal(d);
        if (!geometry.empty()) return geometry;
        // A buried deck's near field is served since momwire#1653 (the
        // four-regime readout, `_near_buried_core.cpp`). A near field over a
        // FINITE ground (GN 0 / GN 2 / GD) asks `near_point_refusal` of its
        // grid.
        for (const Request &r : d.requests) {
            if (r.kind == Request::near_field &&
                (d.ground.kind == Ground::mininec || d.ground.kind == Ground::sommerfeld)) {
                const std::string near = near_field_refusal(d, r);
                if (!near.empty()) return near;
            }
            if (r.kind == Request::far_field && r.range_m < 0.0) return REFUSE_RP_RANGE;
        }
        if (d.requests.empty()) return REFUSE_NO_REQUEST;
    } catch (const Declined &e) {
        declined = e.reason;
    }
    return "";
}

std::string duplicate_wire_refusal(const SeamMesh &mesh, std::size_t copy, std::size_t twin, const std::string &why) {
    const Int &first = mesh.pieces.at(twin).tag, &dup = mesh.pieces.at(copy).tag;
    const std::string named = first != dup ? "tags " + first.str() + " and " + dup.str() : "tag " + first.str();
    return "the GW wires of " + named + " are one wire listed twice, and " + why +
           ", so they cannot be merged into one conductor: delete the copy (tag " + dup.str() +
           "), or make the two copies identical - momwire#1042";
}

std::string internal_error_reason(const std::string &error_kind, const std::string &message) {
    return "INTERNAL ERROR IN MOMWIRE ENGINE - " + error_kind + ": " + message;
}

void node_point(const Wire &w, long long n, long long k, double *out) { grid_point(w, n, k, out); }

bool names_a_grazing_floor(const std::string &message) {
    // `_below_interface._is_grazing_refusal`: each template up to its first
    // field (BURIED_GRAZING_REFUSAL, BURIED_CROSS_GRAZING_REFUSAL)
    static const char *const prefixes[] = {
        "this deck's buried wires reach a below/below pair elevation of theta = ",
        "this deck's cross-medium pairs reach an observer elevation of theta = ",
    };
    for (const char *p : prefixes)
        if (message.compare(0, std::strlen(p), p) == 0) return true;
    return false;
}

// `_medium_spec.is_ends_in_plane_refusal` (momwire#2057): "wire <index> ends
// in the ground plane with no crossing junction there (", the solver's
// sentence for a buried wire whose end stands in the plane with no junction
// earning it, which `_prepare` refuses by name.
bool names_an_end_in_the_plane(const std::string &message) {
    static const char head[] = "wire ";
    static const char tail[] = " ends in the ground plane with no crossing junction there (";
    if (message.compare(0, sizeof head - 1, head) != 0) return false;
    std::size_t i = sizeof head - 1, digits = 0;
    while (i < message.size() && message[i] >= '0' && message[i] <= '9') ++i, ++digits;
    return digits > 0 && message.compare(i, sizeof tail - 1, tail) == 0;
}

double np_pairwise_sum(const double *a, long long n) {
    if (n < 8) {
        double res = 0.0;
        for (long long i = 0; i < n; i++) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j];
        long long i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    long long n2 = n / 2;
    n2 -= n2 % 8;
    return np_pairwise_sum(a, n2) + np_pairwise_sum(a + n2, n - n2);
}

namespace {

// `norm3(points[1:] - points[:-1])` over the first `edges` edges.
std::vector<double> edge_lengths(const double *pts, long long edges) {
    std::vector<double> out(static_cast<size_t>(edges));
    for (long long k = 0; k < edges; k++) out[static_cast<size_t>(k)] = norm3_diff(pts + 3 * (k + 1), pts + 3 * k);
    return out;
}

}  // namespace

double polyline_touch_tol(const double *pts, long long n) {
    const std::vector<double> e = edge_lengths(pts, n - 1);
    const double length = np_pairwise_sum(e.data(), n - 1);
    return 1e-6 * std::max(length, 1e-30);
}

std::vector<long long> SeamPiece::edge_elements() const {
    if (chained()) return edge_counts;
    if (bent()) return std::vector<long long>(static_cast<size_t>(n_points() - 1), 1);
    return {n_elements()};
}

double SeamPiece::length() const {
    if (!bent() && !chained()) return norm3_diff(end(), start());
    const std::vector<double> e = edge_lengths(points.data(), n_points() - 1);
    return np_pairwise_sum(e.data(), n_points() - 1);
}

double SeamPiece::touch_tol() const {
    if (!bent() && !chained()) return ::mw::nec5::touch_tol(start(), end());
    return polyline_touch_tol(points.data(), n_points());
}

double SeamPiece::zmin() const {
    double z = points[2];
    for (long long k = 1; k < n_points(); k++) z = std::min(z, points[static_cast<size_t>(3 * k + 2)]);
    return z;
}

double SeamPiece::zmax() const {
    double z = points[2];
    for (long long k = 1; k < n_points(); k++) z = std::max(z, points[static_cast<size_t>(3 * k + 2)]);
    return z;
}

double SeamPiece::arclength_at(long long node) const {
    const long long k = node - first_node;
    const std::vector<double> e = edge_lengths(points.data(), k);
    return np_pairwise_sum(e.data(), k);
}

std::vector<double> SeamPiece::element_centres() const {
    std::vector<double> out;
    if (bent()) {
        const long long edges = n_points() - 1;
        const std::vector<double> e = edge_lengths(points.data(), edges);
        double run = 0.0;  // `np.cumsum`
        for (long long k = 0; k < edges; k++) {
            run += e[static_cast<size_t>(k)];
            out.push_back(run - 0.5 * e[static_cast<size_t>(k)]);
        }
        return out;
    }
    if (chained()) {
        // each run's own uniform centres, offset by the runs before it
        const long long edges = n_points() - 1;
        const std::vector<double> e = edge_lengths(points.data(), edges);
        double start = 0.0;  // `np.cumsum(edges)[:-1]`, after a leading 0
        for (long long k = 0; k < edges; k++) {
            const long long n = edge_counts[static_cast<size_t>(k)];
            const double step = e[static_cast<size_t>(k)] / static_cast<double>(n);
            for (long long j = 0; j < n; j++) out.push_back(start + (static_cast<double>(j) + 0.5) * step);
            start += e[static_cast<size_t>(k)];
        }
        return out;
    }
    const long long ne = n_elements();
    const double step = length() / static_cast<double>(ne);
    for (long long k = 0; k < ne; k++) out.push_back((static_cast<double>(k) + 0.5) * step);
    return out;
}

namespace {

struct KeyHash {
    size_t operator()(const NodeKey &k) const {
        size_t h = 1469598103934665603ull;
        for (long long v : k) h = (h ^ static_cast<size_t>(v)) * 1099511628211ull;
        return h;
    }
};

// `_node_key`: each coordinate over the grid, rounded half to even.
// `_wire_nodes` takes numpy's int64 path when every |scaled| < 2**62; a
// larger one would be Python's exact int, which declines here.
NodeKey node_key(const double *p) {
    NodeKey k;
    for (int c = 0; c < 3; c++) {
        const double s = std::nearbyint(p[c] / NODE_EPS);
        if (!(std::fabs(s) < 4611686018427387904.0)) throw Declined{"node-key-range"};
        k[c] = static_cast<long long>(s);
    }
    return k;
}

// `_node_grid`'s node k of a wire: `a + (b - a) * (k / n)`, ends authored.
void grid_point(const Wire &w, long long n, long long k, double *out) {
    if (!w.path.empty()) {  // a GA arc or GH helix carries its own nodes (momwire#1669)
        std::copy(w.path[static_cast<size_t>(k)].begin(), w.path[static_cast<size_t>(k)].end(), out);
        return;
    }
    if (k == 0) {
        std::copy(w.end1, w.end1 + 3, out);
        return;
    }
    if (k == n) {
        std::copy(w.end2, w.end2 + 3, out);
        return;
    }
    const double t = static_cast<double>(k) / static_cast<double>(n);
    for (int c = 0; c < 3; c++) out[c] = w.end1[c] + (w.end2[c] - w.end1[c]) * t;
}

// `math.dist`, to within an ulp or two of CPython's (which is correctly
// rounded or nearly so); `_phantom_tags` declines when a comparison is
// closer than that to call.
double dist(const double *p, const double *q) { return norm3_diff(p, q); }
bool too_close(double a, double b) {
    return std::fabs(a - b) <= 1e-12 * std::max(std::fabs(a), std::fabs(b));
}

// `_phantom_tags`: the wires EZNEC parked as circuit NODES (deck order): a
// wire a TL or NT connects to (momwire#1580) that is small and stands clear.
// A comparison within an ulp or two of its threshold declines.
std::vector<Int> phantom_tags(const Deck &d, double wavelength) {
    std::vector<Int> tags;
    if (d.wires.size() < 2) return tags;
    std::vector<Int> connected;
    for (const TransmissionLine &t : d.transmission_lines) {
        connected.push_back(t.end_a.tag);
        connected.push_back(t.end_b.tag);
    }
    for (const Network &n : d.networks) {
        connected.push_back(n.end_a.tag);
        connected.push_back(n.end_b.tag);
    }
    const double extent_limit = 0.05 * wavelength;
    for (size_t i = 0; i < d.wires.size(); i++) {
        const Wire &w = d.wires[i];
        bool card = false;
        for (const Int &t : connected) card = card || t == w.tag;
        if (!card) continue;  // an ordinary wire, however small and far
        // EZNEC's parked node is a GW; a GA or GH is geometry (momwire#1669),
        // and its end-to-end extent is no measure of its size
        if (!w.path.empty()) continue;
        const double extent = dist(w.end1, w.end2);
        if (too_close(extent, extent_limit)) throw Declined{"phantom-threshold"};
        if (!(extent < extent_limit)) continue;
        const double floor = std::max(10.0 * wavelength, 100.0 * extent);
        bool near = false, unsure = false;
        for (size_t j = 0; j < d.wires.size() && !near; j++) {
            if (j == i) continue;
            const double *here[2] = {w.end1, w.end2};
            const double *there[2] = {d.wires[j].end1, d.wires[j].end2};
            for (const double *h : here)
                for (const double *t : there) {
                    const double r = dist(h, t);
                    if (too_close(r, floor))
                        unsure = true;
                    else if (!(r > floor))
                        near = true;
                }
        }
        if (near) continue;
        if (unsure) throw Declined{"phantom-threshold"};
        tags.push_back(w.tag);
    }
    return tags;
}

// The pieces' end keys -> the (piece, end) members meeting there, as
// `build_mesh` groups its junctions.
void junctions_of(SeamMesh &mesh) {
    std::map<NodeKey, std::vector<JunctionEnd>> ends_at;
    for (size_t i = 0; i < mesh.pieces.size(); i++) {
        ends_at[node_key(mesh.pieces[i].start())].emplace_back(i, End::start);
        ends_at[node_key(mesh.pieces[i].end())].emplace_back(i, End::end);
    }
    for (auto &kv : ends_at) {
        if (kv.second.size() < 2) continue;
        std::vector<JunctionEnd> members = kv.second;
        // `_canonical_end`: wire, then start before end
        std::sort(members.begin(), members.end());
        mesh.junctions.push_back(members);
    }
}

// `_assign_columns`.
void assign_columns(SeamMesh &mesh) {
    std::map<JunctionEnd, long long> junction_of;
    for (size_t j = 0; j < mesh.junctions.size(); j++)
        for (const JunctionEnd &m : mesh.junctions[j]) junction_of[m] = static_cast<long long>(j);
    std::map<long long, long long> declared;  // junction -> declaring site
    for (SeamSite &site : mesh.sites) {
        if (site.spelling == SeamSite::virtual_) continue;  // no column, no weight
        long long junction = -1;
        if (!site.contact && site.end != SeamSite::interior) {
            auto it = junction_of.find(
                JunctionEnd(site.piece, site.end == SeamSite::at_start ? End::start : End::end));
            if (it != junction_of.end()) junction = it->second;
        }
        const bool shared = junction >= 0 && mesh.junctions[junction].size() == 2;
        long long first = -1;
        if (shared) {
            auto it = declared.find(junction);
            if (it != declared.end()) first = it->second;
        }
        if (site.spelling == SeamSite::node) {
            site.weight = first < 0 ? site.sign : -site.sign;
        } else if (junction < 0) {
            site.weight = site.sign;
        } else {
            const JunctionEnd self(site.piece,
                                   site.end == SeamSite::at_start ? End::start : End::end);
            const bool side_a = mesh.junctions[junction][0] == self;
            site.weight = side_a ? -site.sign : site.sign;
        }
        if (first >= 0) {
            site.column = mesh.sites[first].column;
            continue;
        }
        if (shared) declared[junction] = site.index;
        std::vector<long long> &ports = site.spelling == SeamSite::gap ? mesh.feeds : mesh.gaps;
        site.column = static_cast<long long>(ports.size());
        ports.push_back(site.index);
    }
    for (SeamSite &site : mesh.sites)
        if (site.spelling == SeamSite::node) site.column += static_cast<long long>(mesh.feeds.size());
}

// `_prepare` from `structure_of` to the constructor's arguments (the ladder
// has already passed), `engine` answering for the basis. Throws Refusal /
// Declined / Raised.
Prepared prepare(const Deck &d, const SeamEngine &engine) {
    // `_prepare`'s wire-loading question is the basis' to serve, and both
    // ported bases serve it. A LUMPED load (LD 0 / 1 / 4)
    // never reaches the solver: it is a port at its node, stamped onto the
    // deck's port algebra after the solve (the run half), so it is meshed as
    // a site like a source. Its impedance is the run half's; here only that
    // `LoadSpec.impedance` cannot raise on it (a non-finite value, or an
    // element whose `omega * L` / `omega * C` underflows to a zero divisor).
    // WIRE loading reaches the solver as keyword arguments (below); a value
    // `configure_loading` or the solve would raise on declines by name.
    for (const auto &tc : d.wire_conductivity)
        // NaN is the loading's own "none" (the C++ and Python solvers both
        // read it so); infinity or a non-positive value declines
        if (!std::isnan(tc.second) && (!std::isfinite(tc.second) || !(tc.second > 0.0)))
            throw Declined{"wire-loading-values"};
    for (const auto &tr : d.wire_distributed_rlc)
        if (!std::isfinite(tr.second.r) || !std::isfinite(tr.second.l) || !std::isfinite(tr.second.c) ||
            (tr.second.kind != "series" && tr.second.kind != "parallel"))
            throw Declined{"wire-loading-values"};
    {
        const double omega = 2.0 * 3.141592653589793 * (d.frequency_mhz * 1e6);
        for (const Load &l : d.loads) {
            const LoadSpec &sp = l.spec;
            if (!std::isfinite(sp.r) || !std::isfinite(sp.l) || !std::isfinite(sp.c) ||
                !std::isfinite(sp.x))
                throw Declined{"load-values"};
            if ((sp.l != 0.0 && !(std::fabs(omega * sp.l) > 1e-290)) ||
                (sp.c != 0.0 && !(std::fabs(omega * sp.c) > 1e-290)))
                throw Declined{"load-values"};
        }
    }
    Prepared p;
    const double frequency = d.frequency_mhz;  // `float(deck.frequency_mhz or 0.0)`
    p.frequency_mhz = frequency;
    p.wavelength = SPEED_OF_LIGHT_MHZ_M / frequency;
    p.omega = 2.0 * 3.141592653589793 * frequency * 1e6;

    // --- `structure_of` ----------------------------------------------------
    // Wire by wire, as `_wire_nodes` meets them. The reader refuses a GW of
    // more than `kMaxWireSegments` segments or with a non-finite field
    // (`gw_field_refusal`); a count past MAX_SEGMENTS still declines here,
    // and so does a coordinate too large for `_node_key` to round (one the
    // geometry cards scaled or moved past the doubles), which Python does
    // not yet refuse in a sentence of its own.
    long long total = 0;
    std::vector<long long> nseg;
    const bool ground_plane = !d.ge_flag.is_zero();
    std::unordered_map<NodeKey, long long, KeyHash> degree;
    double pt[3];
    for (const Wire &w : d.wires) {
        if (!w.segment_count.fits_i64()) throw Declined{"segment-count"};
        const long long n = w.segment_count.i64();
        if (n < 1 || n > MAX_SEGMENTS) throw Declined{"segment-count"};
        total += n;
        if (total > MAX_SEGMENTS) throw Declined{"segment-count"};
        nseg.push_back(n);
        // `np.rint(grid / _NODE_EPS)` under 2**62 everywhere, or
        // `_node_key` point by point (ends authored): NaN and infinity raise
        bool fits = true;
        for (long long k = 0; k <= n && fits; k++) {
            grid_point(w, n, k, pt);
            for (int c = 0; c < 3; c++)
                fits = fits && std::fabs(std::nearbyint(pt[c] / NODE_EPS)) < 4611686018427387904.0;
        }
        if (!fits)
            for (long long k = 0; k <= n; k++) {
                grid_point(w, n, k, pt);
                for (int c = 0; c < 3; c++)
                    if (!std::isfinite(pt[c] / NODE_EPS)) throw Declined{"node-key-range"};
            }
        for (long long k = 0; k <= n; k++) {
            grid_point(w, n, k, pt);
            degree[node_key(pt)] += (k == 0 || k == n) ? 1 : 2;
        }
    }
    for (const Wire &w : d.wires)
        if (!std::isfinite(w.radius)) throw Declined{"non-finite-radius"};
    if (ground_plane)
        for (const Wire &w : d.wires)
            for (const double *e : {w.end1, w.end2})
                if (std::fabs(e[2]) <= NODE_EPS) degree[node_key(e)] += 1;
    p.structure.ground_plane = ground_plane;
    p.structure.node_count = static_cast<long long>(degree.size());
    p.structure.wire_element_count = total;
    for (const auto &kv : degree) p.structure.unknown_count += std::max(kv.second - 1, 0LL);
    if (d.has_symmetry) {
        // `_symmetry_counts`: `structure_of` on the wires the last GX copied
        // (`wires[:block_wires]`), counted on their own
        std::unordered_map<NodeKey, long long, KeyHash> block;
        const size_t m = std::min(d.symmetry.block_wires, d.wires.size());
        for (size_t i = 0; i < m; i++)
            for (long long k = 0; k <= nseg[i]; k++) {
                grid_point(d.wires[i], nseg[i], k, pt);
                block[node_key(pt)] += (k == 0 || k == nseg[i]) ? 1 : 2;
            }
        if (ground_plane)
            for (size_t i = 0; i < m; i++)
                for (const double *e : {d.wires[i].end1, d.wires[i].end2})
                    if (std::fabs(e[2]) <= NODE_EPS) block[node_key(e)] += 1;
        long long per = 0;
        for (const auto &kv : block) per += std::max(kv.second - 1, 0LL);
        p.structure.has_symmetry = true;
        p.structure.symmetry[0] = d.symmetry.sections;
        p.structure.symmetry[1] = per;
        p.structure.symmetry[2] = p.structure.unknown_count - d.symmetry.sections * per;
    }

    // --- `build_mesh` (the delta-gap spelling, cut only at z = 0) -----------
    // A phantom GW becomes NO piece (momwire#1139): its elements stay in
    // `element_of` against piece -1, and its addressed nodes are virtual. A
    // card crossing the plane is cut there (`_wire_runs`, momwire#1281).
    // `cut = issubclass(solver_class, _CUT_SPELLING)`: a basis whose series
    // EMF is a node gap has its GW cut at every node a card addresses inside
    // it (`bounds`), and a K = 2 junction's source is that node gap
    // (`_site_for`'s `node_gaps=cut`). A crossing deck cuts too (momwire#2225:
    // bs2's knot gap on a buried wire is far from converged).
    const SeamBasis &basis = engine.basis();
    const bool cut = basis.cut_spelling;
    p.phantom_tags = phantom_tags(d, p.wavelength);
    const auto is_phantom = [&](const Int &tag) {
        for (const Int &t : p.phantom_tags)
            if (t == tag) return true;
        return false;
    };
    // `_addressed_nodes`: the sources', the lumped loads' and the network
    // ends' (lines, then networks, end A before end B), per tag.
    std::map<Int, std::set<long long>> addressed;
    for (const Source &s : d.sources) {
        if (!s.at.node.fits_i64()) throw Declined{"node-range"};
        addressed[s.at.tag].insert(s.at.node.i64());
    }
    for (const Load &l : d.loads) {
        if (!l.at.node.fits_i64()) throw Declined{"node-range"};
        addressed[l.at.tag].insert(l.at.node.i64());
    }
    {
        std::vector<Node> network_ends;
        for (const TransmissionLine &t : d.transmission_lines) {
            network_ends.push_back(t.end_a);
            network_ends.push_back(t.end_b);
        }
        for (const Network &n : d.networks) {
            network_ends.push_back(n.end_a);
            network_ends.push_back(n.end_b);
        }
        for (const Node &at : network_ends) {
            if (!at.node.fits_i64()) throw Declined{"node-range"};
            addressed[at.tag].insert(at.node.i64());
        }
    }
    const std::vector<PlaneCrossing> crossings = plane_crossings(d);
    const std::set<NodeKey> cnodes = crossing_nodes(d);
    SeamMesh &mesh = p.mesh;
    // (tag, node) -> (piece, end) for a node at a piece end; (piece, metres
    // along it) for an addressed node strictly inside a piece.
    // (tag, node) -> its piece, which end of it, and +1 or -1: whether the
    // card runs along the piece or, on a chained one only, against it
    struct PieceEnd {
        long long piece;
        End end;
        int sense;
    };
    std::map<std::pair<Int, long long>, PieceEnd, PairLess> piece_of_node;
    std::map<std::pair<Int, long long>, std::pair<long long, double>, PairLess> inside_piece;
    // a repeated tag's addresses are its FIRST wire's (`_serve.build_mesh`,
    // momwire#1695): only that wire takes the tag's cuts and (tag, node) entries
    std::set<Int> owned;
    // `_junction_cuts` (momwire#2093): the nodes inside a wire where another
    // wire's node lands -- an interior node's degree above its own two --
    // except where either of the wire's own elements there is another wire's
    // too (overlapping metal, meshed as before)
    std::vector<std::vector<long long>> joins(d.wires.size());
    std::set<std::pair<Int, long long>, PairLess> joined;
    {
        std::vector<std::vector<long long>> candidates(d.wires.size());
        bool any = false;
        for (size_t i = 0; i < d.wires.size(); i++) {
            const Wire &w = d.wires[i];
            if (is_phantom(w.tag)) continue;
            for (long long k = 1; k < nseg[i]; k++) {
                grid_point(w, nseg[i], k, pt);
                const auto dg = degree.find(node_key(pt));
                if (dg != degree.end() && dg->second > 2) {
                    candidates[i].push_back(k);
                    any = true;
                }
            }
        }
        if (any) {
            const auto wire_keys = [&](size_t i) {
                std::vector<NodeKey> keys;
                for (long long k = 0; k <= nseg[i]; k++) {
                    grid_point(d.wires[i], nseg[i], k, pt);
                    keys.push_back(node_key(pt));
                }
                return keys;
            };
            const auto element = [](const NodeKey &a, const NodeKey &b) {
                return a < b ? std::make_pair(a, b) : std::make_pair(b, a);
            };
            // element (its two node keys, unordered) -> the wires carrying it
            std::map<std::pair<NodeKey, NodeKey>, std::set<size_t>> carriers;
            std::vector<std::vector<NodeKey>> keys(d.wires.size());
            for (size_t i = 0; i < d.wires.size(); i++) {
                if (is_phantom(d.wires[i].tag)) continue;
                keys[i] = wire_keys(i);
                for (size_t k = 0; k + 1 < keys[i].size(); k++)
                    carriers[element(keys[i][k], keys[i][k + 1])].insert(i);
            }
            const auto shared = [&](size_t i, const NodeKey &a, const NodeKey &b) {
                const std::set<size_t> &c = carriers[element(a, b)];
                return c.size() > (c.count(i) ? 1u : 0u);
            };
            for (size_t i = 0; i < d.wires.size(); i++)
                for (long long k : candidates[i]) {
                    const auto &ks = keys[i];
                    const size_t q = static_cast<size_t>(k);
                    if (shared(i, ks[q - 1], ks[q]) || shared(i, ks[q], ks[q + 1])) continue;
                    joins[i].push_back(k);
                    joined.insert({d.wires[i].tag, k});
                }
        }
    }
    // `_join_branches`: the piece end a card at a junction cut names, by the
    // segment it names (an explicit end 1 names segment node + 1)
    std::map<std::pair<Int, long long>, End, PairLess> branches;
    if (!joined.empty()) {
        std::vector<std::pair<Node, bool>> named;  // (address, names segment node + 1)
        for (const Source &s : d.sources) named.emplace_back(s.at, s.end_code == Int(1));
        for (const Load &l : d.loads) named.emplace_back(l.at, l.end_code == Int(1));
        for (const TransmissionLine &t : d.transmission_lines) {
            named.emplace_back(t.end_a, false);
            named.emplace_back(t.end_b, false);
        }
        for (const Network &n : d.networks) {
            named.emplace_back(n.end_a, false);
            named.emplace_back(n.end_b, false);
        }
        for (const auto &nm : named) {
            const long long node = nm.first.node.i64();
            const std::pair<Int, long long> key{nm.first.tag, node};
            if (!joined.count(key)) continue;
            const End which = nm.second ? End::start : End::end;
            const auto ins = branches.emplace(key, which);
            if (ins.first->second != which)
                throw Refusal{"cards address node " + std::to_string(node) + " of tag " + nm.first.tag.str() +
                              " through both of its segments (" + std::to_string(node) + " and " +
                              std::to_string(node + 1) + "); another wire joins wire " + nm.first.tag.str() +
                              " at that node, so the two name different branches of one junction, and "
                              "this seam serves one branch per address"};
        }
    }
    // piece -> the wire it was cut from, and whether each wire owns its tag,
    // for `_chain_collinear`
    std::vector<size_t> piece_wire;
    std::vector<bool> owners(d.wires.size(), false);
    for (size_t i = 0; i < d.wires.size(); i++) {
        const Wire &w = d.wires[i];
        const long long last = nseg[i];
        const bool owner = owned.insert(w.tag).second;
        owners[i] = owner;
        if (is_phantom(w.tag)) {
            for (long long k = 0; k < last; k++) mesh.element_of.emplace_back(-1, k);
            continue;
        }
        std::vector<long long> inside_nodes;
        {
            auto it = owner ? addressed.find(w.tag) : addressed.end();
            if (it != addressed.end())
                for (long long k : it->second)
                    if (0 < k && k < last) inside_nodes.push_back(k);
        }
        const auto node_pt = [&](long long k, double *out) { grid_point(w, last, k, out); };
        struct Run {
            long long a, b;
            double start[3], end[3];
            bool cut_start, cut_end;
        };
        std::vector<Run> runs;
        const PlaneCrossing *c = crossings.empty() ? nullptr : crossing_for(crossings, w.tag);
        const auto plain = [&](long long a, long long b) {
            Run r;
            r.a = a;
            r.b = b;
            node_pt(a, r.start);
            node_pt(b, r.end);
            r.cut_start = r.cut_end = false;
            return r;
        };
        // `bounds = [0, *addressed_inside, last] if cut else [0, last]`, and
        // every junction cut
        std::set<long long> bounds{0, last};
        if (cut) bounds.insert(inside_nodes.begin(), inside_nodes.end());
        bounds.insert(joins[i].begin(), joins[i].end());
        std::map<long long, long long> ending_at;  // junction cut -> the piece ending there
        if (c == nullptr) {
            std::vector<long long> v(bounds.begin(), bounds.end());
            for (size_t q = 0; q + 1 < v.size(); q++) runs.push_back(plain(v[q], v[q + 1]));
        } else if (c->node >= 0) {
            const long long k = c->node;
            std::set<long long> cuts(bounds);
            cuts.insert(k);
            std::vector<long long> v(cuts.begin(), cuts.end());
            for (size_t q = 0; q + 1 < v.size(); q++) {
                Run r = plain(v[q], v[q + 1]);
                if (r.a == k) std::copy(c->point, c->point + 3, r.start);
                if (r.b == k) std::copy(c->point, c->point + 3, r.end);
                runs.push_back(r);
            }
        } else {
            // the bounds at or before j (and j), the cut segment's two
            // halves, the bounds after j (and j + 1)
            const long long j = c->segment;
            std::set<long long> below{j}, above{j + 1};
            for (long long n : bounds) (n <= j ? below : above).insert(n);
            const std::vector<long long> vb(below.begin(), below.end()), va(above.begin(), above.end());
            for (size_t q = 0; q + 1 < vb.size(); q++) runs.push_back(plain(vb[q], vb[q + 1]));
            Run lo = plain(j, j + 1);
            std::copy(c->point, c->point + 3, lo.end);
            lo.cut_end = true;
            runs.push_back(lo);
            Run hi = plain(j, j + 1);
            std::copy(c->point, c->point + 3, hi.start);
            hi.cut_start = true;
            runs.push_back(hi);
            for (size_t q = 0; q + 1 < va.size(); q++) runs.push_back(plain(va[q], va[q + 1]));
        }
        // `_closes_on_itself` / `_closure_runs`: a closed bent wire, cut, takes
        // its last and first runs as one piece through the closure (node
        // last + j is deck node j), so its card's start is no junction. The
        // node-gap spelling only: every addressed node is then a run end.
        bool rerooted = false;
        if (cut && runs.size() > 1 && owner && c == nullptr && !w.path.empty()) {
            double p0[3], pl[3];
            node_pt(0, p0);
            node_pt(last, pl);
            const NodeKey k0 = node_key(p0);
            const auto dg = degree.find(k0);
            const auto at = addressed.find(w.tag);
            const bool port = at != addressed.end() && (at->second.count(0) || at->second.count(last));
            if (k0 == node_key(pl) && dg != degree.end() && dg->second == 2 && !port) {
                Run m = runs.back();
                m.b = runs.front().b + last;
                std::copy(runs.front().end, runs.front().end + 3, m.end);
                runs.erase(runs.begin());
                runs.back() = m;
                rerooted = true;
            }
        }
        const size_t wire_elements = mesh.element_of.size();
        long long lower_half = -1;
        for (const Run &r : runs) {
            // a rerooted piece runs past node `last` (= node 0) to node b - last
            const long long node_b = r.b > last ? r.b - last : r.b;
            const long long index = static_cast<long long>(mesh.pieces.size());
            SeamPiece piece;
            piece.tag = w.tag;
            piece.first_node = r.a;
            piece.last_node = r.b;
            if (!w.path.empty()) {
                // a bent wire's run is its nodes (momwire#1669), never split
                // at the plane
                piece.points.clear();
                for (long long k = r.a; k <= r.b; k++) {
                    const size_t q = static_cast<size_t>(k > last ? k - last : k);
                    piece.points.insert(piece.points.end(), w.path[q].begin(), w.path[q].end());
                }
            } else {
                std::copy(r.start, r.start + 3, piece.points.begin());
                std::copy(r.end, r.end + 3, piece.points.begin() + 3);
            }
            piece.radius = w.radius;
            piece.cut_start = r.cut_start;
            piece.cut_end = r.cut_end;
            mesh.pieces.push_back(piece);
            piece_wire.push_back(i);
            if (owner && !r.cut_start) piece_of_node[{w.tag, r.a}] = {index, End::start, 1};
            if (owner && !r.cut_end) {
                piece_of_node.emplace(std::make_pair(w.tag, node_b), PieceEnd{index, End::end, 1});
                ending_at[node_b] = index;
            }
            for (long long k : inside_nodes)
                if (r.a < k && k < r.b) {
                    double pk[3];
                    node_pt(k, pk);
                    const SeamPiece &held = mesh.pieces[static_cast<size_t>(index)];
                    inside_piece[{w.tag, k}] = {
                        index, held.bent() ? held.arclength_at(k) : norm3_diff(pk, held.start())};
                }
            if (r.cut_end) {
                lower_half = index;
                continue;
            }
            if (r.cut_start) {
                // `_split_element`: the half holding the element's old centre.
                const SeamPiece &first = mesh.pieces[static_cast<size_t>(lower_half)];
                double a[3], b[3], centre[3];
                node_pt(first.first_node, a);
                node_pt(first.last_node, b);
                for (int q = 0; q < 3; q++) centre[q] = 0.5 * (a[q] + b[q]);
                SplitElement split;
                split.lower = lower_half;
                split.upper = index;
                const double s0 = norm3_diff(centre, first.start());
                if (s0 <= first.length()) {
                    split.centre_piece = lower_half;
                    split.centre_s = s0;
                } else {
                    split.centre_piece = index;
                    split.centre_s = norm3_diff(centre, mesh.pieces[static_cast<size_t>(index)].start());
                }
                mesh.split_elements[static_cast<long long>(mesh.element_of.size())] = split;
                mesh.element_of.emplace_back(split.centre_piece, 0);
                continue;
            }
            for (long long k = 0; k < r.b - r.a; k++) mesh.element_of.emplace_back(index, k);
        }
        if (rerooted) {
            // appended in run order, from deck element b0 (the first run's
            // end), wrapping; rotated back to deck order
            const long long lead = last - (runs.back().b - last);
            std::rotate(mesh.element_of.begin() + static_cast<std::ptrdiff_t>(wire_elements),
                        mesh.element_of.begin() + static_cast<std::ptrdiff_t>(wire_elements) + lead,
                        mesh.element_of.end());
        }
        if (owner)
            for (long long k : joins[i]) {
                const auto br = branches.find({w.tag, k});
                const auto ea = ending_at.find(k);
                if ((br == branches.end() || br->second == End::end) && ea != ending_at.end())
                    piece_of_node[{w.tag, k}] = {ea->second, End::end, 1};
            }
    }
    // `_chain_collinear` (momwire#2507; Steve, 2026-12-30), the node-gap
    // spelling only: two straight cards that continue one line through a
    // joint where nothing else meets are one piece, the joint an interior
    // knot (C1), whichever way each card is drawn (momwire#2535). The
    // condition is `_chain_link`'s, part for part.
    if (cut) {
        const auto addressed_at = [&](const Int &tag, long long node) {
            const auto it = addressed.find(tag);
            return it != addressed.end() && it->second.count(node) > 0;
        };
        const auto conductivity = [&](const Int &tag, double &out) {
            for (const auto &tc : d.wire_conductivity)
                if (tc.first == tag) {
                    out = tc.second;
                    return true;
                }
            return false;
        };
        const auto rlc = [&](const Int &tag) -> const DistributedRLC * {
            for (const auto &tr : d.wire_distributed_rlc)
                if (tr.first == tag) return &tr.second;
            return nullptr;
        };
        // the piece ends `x` and `y`, which meet at one fused node
        const auto link = [&](const JunctionEnd &x, const JunctionEnd &y) {
            const SeamPiece &first = mesh.pieces[static_cast<size_t>(x.first)],
                            &second = mesh.pieces[static_cast<size_t>(y.first)];
            const size_t wa = piece_wire[static_cast<size_t>(x.first)],
                         wb = piece_wire[static_cast<size_t>(y.first)];
            if (wa == wb || !owners[wa] || !owners[wb]) return false;
            const Wire &a = d.wires[wa], &b = d.wires[wb];
            if (a.tag == b.tag || !a.path.empty() || !b.path.empty()) return false;
            if (!crossings.empty() && (crossing_for(crossings, a.tag) != nullptr ||
                                       crossing_for(crossings, b.tag) != nullptr))
                return false;
            if (first.bent() || second.bent() || first.chained() || second.chained()) return false;
            if (first.cut_start || first.cut_end || second.cut_start || second.cut_end) return false;
            // the joint is an end of each card, not a cut inside one, and no
            // card names it
            const auto open_end = [&](const SeamPiece &piece, size_t w, End which) {
                const long long node = which == End::start ? piece.first_node : piece.last_node;
                const long long end = which == End::start ? 0 : nseg[w];
                return node == end && !addressed_at(d.wires[w].tag, end);
            };
            if (!open_end(first, wa, x.second) || !open_end(second, wb, y.second)) return false;
            if (!(a.radius == b.radius)) return false;
            double sa = 0.0, sb = 0.0;
            const bool ha = conductivity(a.tag, sa), hb = conductivity(b.tag, sb);
            if (ha != hb || (ha && !(sa == sb))) return false;
            const DistributedRLC *ra = rlc(a.tag), *rb = rlc(b.tag);
            if ((ra == nullptr) != (rb == nullptr)) return false;
            if (ra != nullptr && !(ra->kind == rb->kind && ra->r == rb->r && ra->l == rb->l &&
                                   ra->c == rb->c && ra->skin == rb->skin))
                return false;
            // the line through the joint: far end of `x`'s piece, joint, far
            // end of `y`'s
            const bool x_start = x.second == End::start, y_start = y.second == End::start;
            const double *from = x_start ? first.end() : first.start();
            const double *joint = x_start ? first.start() : first.end();
            const double *near = y_start ? second.start() : second.end();
            const double *to = y_start ? second.end() : second.start();
            // neither piece touches a crossing junction (momwire#1281's
            // hand-split twin)
            if (!cnodes.empty() && (cnodes.count(node_key(from)) || cnodes.count(node_key(joint)) ||
                                    cnodes.count(node_key(to))))
                return false;
            if (d.ground.kind != Ground::free_space && std::fabs(joint[2]) <= NODE_EPS) return false;
            double ax = joint[0] - from[0], ay = joint[1] - from[1], az = joint[2] - from[2];
            double bx = to[0] - near[0], by = to[1] - near[1], bz = to[2] - near[2];
            const double la = std::sqrt((ax * ax + ay * ay) + az * az);
            const double lb = std::sqrt((bx * bx + by * by) + bz * bz);
            if (!(la > 0.0 && lb > 0.0)) return false;
            ax /= la, ay /= la, az /= la;
            bx /= lb, by /= lb, bz /= lb;
            const double cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
            const double dot = (ax * bx + ay * by) + az * bz;
            return dot > 0.0 && std::sqrt((cx * cx + cy * cy) + cz * cz) <= CHAIN_SINE;
        };
        // fused node -> the piece ends there
        std::map<NodeKey, std::vector<JunctionEnd>> ends;
        for (size_t k = 0; k < mesh.pieces.size(); k++) {
            ends[node_key(mesh.pieces[k].start())].emplace_back(static_cast<long long>(k), End::start);
            ends[node_key(mesh.pieces[k].end())].emplace_back(static_cast<long long>(k), End::end);
        }
        std::map<JunctionEnd, JunctionEnd> links;  // both ways
        for (const auto &kv : ends) {
            if (kv.second.size() != 2) continue;
            const auto dg = degree.find(kv.first);
            if (dg == degree.end() || dg->second != 2) continue;
            const JunctionEnd &x = kv.second[0], &y = kv.second[1];
            if (link(x, y)) {
                links[x] = y;
                links[y] = x;
            }
        }
        if (!links.empty()) {
            const auto other = [](End e) { return e == End::start ? End::end : End::start; };
            // `_chain_runs`: the chains by their first piece, each piece with
            // whether the chain runs from its end to its start. A chain runs
            // the way its lowest-numbered piece does.
            using ChainRun = std::pair<long long, bool>;
            const auto follow = [&](long long piece, bool backwards) {
                std::vector<ChainRun> met{{piece, backwards}};
                End leave = backwards ? End::start : End::end;
                for (auto it = links.find({piece, leave}); it != links.end(); it = links.find({piece, leave})) {
                    const JunctionEnd next = it->second;
                    bool seen = false;  // straight joints cannot close a ring
                    for (const ChainRun &m : met) seen = seen || m.first == next.first;
                    if (seen) break;
                    piece = next.first;
                    met.emplace_back(piece, next.second == End::end);
                    leave = other(next.second);
                }
                return met;
            };
            std::map<long long, std::vector<ChainRun>> chains;
            std::vector<long long> head_of(mesh.pieces.size(), -1);  // -1: in no chain yet
            for (size_t k = 0; k < mesh.pieces.size(); k++) {
                if (head_of[k] >= 0) continue;
                const long long index = static_cast<long long>(k);
                const std::vector<ChainRun> back = follow(index, true), on = follow(index, false);
                std::vector<ChainRun> chain;
                for (size_t q = back.size() - 1; q > 0; q--) chain.emplace_back(back[q].first, !back[q].second);
                chain.insert(chain.end(), on.begin(), on.end());
                const long long head = chain.front().first;
                for (const ChainRun &m : chain) head_of[static_cast<size_t>(m.first)] = head;
                if (chain.size() > 1) chains[head] = std::move(chain);
            }
            struct Where {
                long long piece = -1, offset = 0;
                bool reversed = false;
            };
            std::vector<Where> where(mesh.pieces.size());
            std::vector<SeamPiece> joined;
            for (size_t k = 0; k < mesh.pieces.size(); k++) {
                if (head_of[k] != static_cast<long long>(k)) continue;  // placed with its chain's first piece
                const long long next = static_cast<long long>(joined.size());
                const auto found = chains.find(static_cast<long long>(k));
                if (found == chains.end()) {
                    where[k].piece = next;
                    joined.push_back(mesh.pieces[k]);
                    continue;
                }
                const std::vector<ChainRun> &chain = found->second;
                const SeamPiece &head = mesh.pieces[k], &tail = mesh.pieces[static_cast<size_t>(chain.back().first)];
                SeamPiece m;
                m.tag = head.tag;
                m.first_node = chain.front().second ? head.last_node : head.first_node;
                m.last_node = chain.back().second ? tail.first_node : tail.last_node;
                m.radius = head.radius;
                const double *start = chain.front().second ? head.end() : head.start();
                m.points.assign(start, start + 3);
                long long offset = 0;
                for (const ChainRun &r : chain) {
                    const SeamPiece &member = mesh.pieces[static_cast<size_t>(r.first)];
                    Where &at = where[static_cast<size_t>(r.first)];
                    at.piece = next, at.offset = offset, at.reversed = r.second;
                    offset += member.n_elements();
                    const double *to = r.second ? member.start() : member.end();
                    m.points.insert(m.points.end(), to, to + 3);
                    m.edge_counts.push_back(member.n_elements());
                    m.tags.push_back(member.tag);
                }
                joined.push_back(std::move(m));
            }
            for (size_t index = 0; index < mesh.element_of.size(); index++) {
                auto &e = mesh.element_of[index];
                if (e.first < 0) continue;
                const Where &w = where[static_cast<size_t>(e.first)];
                long long element = e.second;
                if (w.reversed) {
                    mesh.reversed_elements.insert(static_cast<long long>(index));
                    element = mesh.pieces[static_cast<size_t>(e.first)].n_elements() - 1 - element;
                }
                e = {w.piece, w.offset + element};
            }
            mesh.pieces = std::move(joined);
            for (auto it = piece_of_node.begin(); it != piece_of_node.end();) {
                PieceEnd &at = it->second;
                if (links.count({at.piece, at.end})) {  // inside a chain now, and no card names it
                    it = piece_of_node.erase(it);
                    continue;
                }
                const Where &w = where[static_cast<size_t>(at.piece)];
                at.piece = w.piece;
                if (w.reversed) {
                    at.end = other(at.end);
                    at.sense = -at.sense;
                }
                ++it;
            }
            for (auto &kv : inside_piece) kv.second.first = where[static_cast<size_t>(kv.second.first)].piece;
            for (auto &kv : mesh.split_elements) {
                kv.second.lower = where[static_cast<size_t>(kv.second.lower)].piece;
                kv.second.upper = where[static_cast<size_t>(kv.second.upper)].piece;
                kv.second.centre_piece = where[static_cast<size_t>(kv.second.centre_piece)].piece;
            }
        }
    }
    junctions_of(mesh);

    // One site per addressed node (`_site_for`).
    for (const auto &kv : addressed) {
        const Int &tag = kv.first;
        long long w = -1;  // `Structure.index_of`
        for (size_t i = 0; i < d.wires.size(); i++)
            if (d.wires[i].tag == tag) {
                w = static_cast<long long>(i);
                break;
            }
        for (long long node : kv.second) {
            const Node at{tag, Int(node)};
            SeamSite site;
            site.at = at;
            const auto inside = inside_piece.find({tag, node});
            const auto where = piece_of_node.find({tag, node});
            if (is_phantom(tag)) {
                // `_site_for`: a phantom node is a deck port and nothing else
                site.spelling = SeamSite::virtual_;
                site.piece = -1;
                site.end = SeamSite::none;
                site.sign = 0.0;
            } else if (inside != inside_piece.end()) {
                // `_interior_site`
                grid_point(d.wires[w], nseg[w], node, pt);
                const auto dg = degree.find(node_key(pt));
                const long long deg = dg == degree.end() ? 0 : dg->second;
                if (deg != 2)
                    throw Refusal{at_of(at) + " addresses a node INSIDE wire " + tag.str() +
                                  " where " + std::to_string(deg - 2) +
                                  " more element ends meet; this basis spells a series EMF as "
                                  "a delta gap, which drives one wire's own knot and would "
                                  "leave the others unconnected"};
                site.spelling = SeamSite::gap;
                site.piece = inside->second.first;
                site.end = SeamSite::interior;
                site.sign = 1.0;
                site.arclength = inside->second.second;
            } else {
                if (where == piece_of_node.end())
                    throw Refusal{"no wire piece carries node " + std::to_string(node) +
                                  " of tag " + tag.str()};
                const long long pi = where->second.piece;
                const End which = where->second.end;
                const int sense = where->second.sense;
                const SeamPiece &piece = mesh.pieces[static_cast<size_t>(pi)];
                const bool start = which == End::start;
                const double *point = start ? piece.start() : piece.end();
                const NodeKey key = node_key(point);
                bool in_junction = false;
                for (const auto &g : mesh.junctions)
                    for (const JunctionEnd &e : g)
                        if (e == JunctionEnd(pi, which)) in_junction = true;
                if (cnodes.count(key) && in_junction) {
                    // `_crossing_site` (momwire#1282), in the basis' spelling
                    const std::vector<JunctionEnd> *members = nullptr;
                    for (const auto &g : mesh.junctions) {
                        for (const JunctionEnd &e : g)
                            if (e == JunctionEnd(pi, which)) members = &g;
                        if (members != nullptr) break;
                    }
                    int above = 0, below = 0, plane = 0;
                    for (const JunctionEnd &m : *members) {
                        const SeamPiece &mp = mesh.pieces[static_cast<size_t>(m.first)];
                        const double tol = mp.touch_tol();
                        if (mp.zmax() > tol)
                            above++;
                        else if (mp.zmin() < -tol)
                            below++;
                        else
                            plane++;
                    }
                    if (!(above == 1 && plane == 0 && members->size() >= 2)) {
                        const long long count = static_cast<long long>(members->size());
                        if (above > 0 && below > 0)
                            throw Refusal{
                                at_of(at) + " puts a series source on a crossing junction in the "
                                "ground plane where " + std::to_string(count) + " wires meet (" +
                                std::to_string(above) + " above the ground, " + std::to_string(below) +
                                " buried). A source on a crossing node is served under ONE wire "
                                "rising from it (momwire#1282, momwire#1569); with " +
                                std::to_string(above) + " rising wires it would sit between the "
                                "named wire and the others together, which has no measured spelling "
                                "at a crossing node. Join the rising wires above the ground, or put "
                                "the source on the rising wire one segment up"};
                        throw Refusal{at_of(at) +
                                      " addresses a node where several wires meet IN the "
                                      "ground plane; a series source at a grounded junction is "
                                      "not served at this seam"};
                    }
                    // momwire#1569: at three or more members an arclength
                    // cannot name the branch, so it is the node port
                    site.spelling = basis.crossing_node_spelling || members->size() >= 3 ? SeamSite::node
                                                                                 : SeamSite::gap;
                    site.piece = pi;
                    site.end = start ? SeamSite::at_start : SeamSite::at_end;
                    site.sign = start ? 1.0 : -1.0;
                    site.arclength = start ? 0.0 : piece.length();
                    site.crossing = true;
                } else {
                    const bool grounded = ground_plane && std::fabs(point[2]) <= NODE_EPS;
                    const auto dg = degree.find(key);
                    if (dg == degree.end()) throw Declined{"degree-key"};
                    const long long meeting = dg->second - (grounded ? 1 : 0);
                    site.piece = pi;
                    site.end = start ? SeamSite::at_start : SeamSite::at_end;
                    site.arclength = start ? 0.0 : piece.length();
                    if (meeting >= 2) {
                        if (grounded)
                            throw Refusal{at_of(at) +
                                          " addresses a node where several wires meet IN the "
                                          "ground plane; a series source at a grounded junction is "
                                          "not served at this seam"};
                        site.spelling = cut || meeting >= 3 ? SeamSite::node : SeamSite::gap;
                        // the card's sign, not the piece's (`_site_for`)
                        site.sign = static_cast<double>(start ? sense : -sense);
                    } else if (grounded &&
                               !((start ? piece.end() : piece.start())[2] <
                                 -touch_tol(piece.start(), piece.end()))) {
                        // momwire#2222: a BURIED wire's lone end in the plane
                        // is a free end, not a contact
                        site.spelling = SeamSite::gap;
                        site.sign = static_cast<double>(sense);
                        site.contact = true;
                    } else {
                        throw Refusal{at_of(at) + " addresses a FREE end of wire " + tag.str() +
                                      " - nothing carries current past a lone conductor end, so "
                                      "there is no path for a source, a load or a network "
                                      "connection to sit in"};
                    }
                }
            }
            site.index = static_cast<long long>(mesh.sites.size());
            mesh.sites.push_back(site);
        }
    }
    assign_columns(mesh);

    // --- `_check_one_port_per_drive` ---------------------------------------
    // Two addresses on one cut: set voltages are served (generators in series
    // across the one port); an EX 4 among the cards, or a network end on
    // either side, is refused by name.
    {
        const std::vector<std::pair<Node, std::string>> network = network_points(d);
        std::vector<long long> columns;  // in first-appearance order
        std::map<long long, std::vector<const Source *>> on_column;
        for (const Source &s : d.sources) {
            const SeamSite *site = nullptr;
            for (const SeamSite &x : mesh.sites)
                if (same_node(x.at, s.at)) site = &x;
            if (site == nullptr || site->column < 0) continue;
            if (on_column.find(site->column) == on_column.end()) columns.push_back(site->column);
            on_column[site->column].push_back(&s);
        }
        for (long long column : columns) {
            const std::vector<const Source *> &sources = on_column[column];
            std::vector<Node> addresses;
            for (const Source *s : sources) {
                bool known = false;
                for (const Node &a : addresses)
                    if (same_node(a, s->at)) known = true;
                if (!known) addresses.push_back(s->at);
            }
            if (addresses.size() < 2) continue;
            std::string why;
            for (const Source *s : sources)
                if (!s->kind.is_zero()) why = TWO_DRIVES_WITH_A_CURRENT;
            if (why.empty())
                for (const Node &a : addresses) {
                    for (const auto &kv : network)
                        if (same_node(kv.first, a)) {
                            why = two_drives_at_a_network(at_of(a), kv.second);
                            break;
                        }
                    if (!why.empty()) break;
                }
            if (!why.empty()) throw Refusal{refuse_two_drives_one_port(at_of(addresses[0]), at_of(addresses[1]), why)};
        }
    }
    // --- `_check_pinned_phantoms` (momwire#1314) ----------------------------
    {
        std::vector<std::pair<std::string, Node>> ends;
        for (const TransmissionLine &t : d.transmission_lines) {
            ends.emplace_back("a TL card", t.end_a);
            ends.emplace_back("a TL card", t.end_b);
        }
        const auto nonzero = [](const double y[2]) { return y[0] != 0.0 || y[1] != 0.0; };
        for (const Network &n : d.networks) {
            if (nonzero(n.y11) || nonzero(n.y12)) ends.emplace_back("an NT card", n.end_a);
            if (nonzero(n.y22) || nonzero(n.y12)) ends.emplace_back("an NT card", n.end_b);
        }
        for (const auto &end : ends) {
            const Node &at = end.second;
            long long count = 0;
            for (const auto &other : ends)
                if (same_node(other.second, at)) count++;
            bool pinned = false, driven = false;
            for (const Load &l : d.loads)
                if (same_node(l.at, at)) pinned = true;
            for (const Source &s : d.sources)
                if (same_node(s.at, at)) driven = true;
            const SeamSite *site = nullptr;
            for (const SeamSite &x : mesh.sites)
                if (same_node(x.at, at)) site = &x;
            if (site != nullptr && site->spelling == SeamSite::virtual_ && !pinned && !driven &&
                count == 1)
                throw Refusal{refuse_unpinned_phantom(end.first, at_of(at), at.tag.str())};
        }
    }
    for (const Source &s : d.sources) {
        bool dup = false;
        for (const Node &n : p.source_sites)
            if (same_node(n, s.at)) dup = true;
        if (!dup) p.source_sites.push_back(s.at);
    }

    // --- `_medium`, `_ground_kwargs` ----------------------------------------
    const bool has_ground = d.ground.kind != Ground::free_space;
    if (d.ground.kind == Ground::mininec || d.ground.kind == Ground::sommerfeld) {
        p.has_medium = true;
        p.medium_eps_r = d.ground.eps_r;
        const bool negative = d.ground.kind == Ground::mininec ? d.ground.sigma_sets_im_epsc
                                                               : d.ground.sigma < 0.0;
        if (negative) {
            p.medium_eps_c[0] = d.ground.eps_r;
            p.medium_eps_c[1] = d.ground.sigma;
            p.medium_sigma = -d.ground.sigma / (p.wavelength * EPSC_CONDUCTIVITY_FACTOR);
        } else {
            p.medium_sigma = d.ground.sigma;
            p.medium_eps_c[0] = d.ground.eps_r;
            p.medium_eps_c[1] = -p.medium_sigma * p.wavelength * EPSC_CONDUCTIVITY_FACTOR;
        }
    }

    // --- `_check_basis_can_host` -------------------------------------------
    engine.check_can_host(d, p, has_ground);

    // --- `_cards`: the TL / NT cards resolved onto sites, lines first --------
    {
        const auto site_of = [&](const Node &at) {
            for (const SeamSite &x : mesh.sites)
                if (same_node(x.at, at)) return x.index;
            throw std::logic_error("a network end with no site");
        };
        const auto wire_index = [&](const Int &tag) {
            for (size_t i = 0; i < d.wires.size(); i++)
                if (d.wires[i].tag == tag) return static_cast<long long>(i);
            throw Refusal{"no GW card declares tag " + tag.str()};
        };
        // `_signed_segment`: `first_element(tag) + max(node, 1) - 1`, negated
        // for a "-1" node
        const auto signed_segment = [&](const Node &at) {
            const long long w = wire_index(at.tag);
            long long first = 1;
            for (long long i = 0; i < w; i++) first += nseg[static_cast<size_t>(i)];
            const long long node = at.node.i64();
            const long long seg = first + std::max(node, 1LL) - 1;
            return node == 0 ? -seg : seg;
        };
        for (const TransmissionLine &t : d.transmission_lines) {
            double length = t.length_m;
            if (length == 0.0) {  // `line.length_m or norm3(a - b)`
                double pa[3], pb[3];
                const long long wa = wire_index(t.end_a.tag), wb = wire_index(t.end_b.tag);
                grid_point(d.wires[wa], nseg[wa], t.end_a.node.i64(), pa);
                grid_point(d.wires[wb], nseg[wb], t.end_b.node.i64(), pb);
                length = norm3_diff(pa, pb);
            }
            if (length == 0.0) throw Refusal{refuse_zero_length_line(at_of(t.end_a), at_of(t.end_b))};
            SeamCard c;
            c.kind = SeamCard::tl;
            c.payload[0] = t.z0;
            c.payload[1] = length;
            for (int k = 0; k < 4; k++) c.payload[2 + k] = t.shunt[k];
            c.site_a = site_of(t.end_a);
            c.site_b = site_of(t.end_b);
            c.tag_from = t.end_a.tag;
            c.segment_from = signed_segment(t.end_a);
            c.tag_to = t.end_b.tag;
            c.segment_to = signed_segment(t.end_b);
            p.cards.push_back(c);
        }
        for (const Network &n : d.networks) {
            SeamCard c;
            c.kind = SeamCard::nt;
            const double payload[6] = {n.y11[0], n.y11[1], n.y12[0], n.y12[1], n.y22[0], n.y22[1]};
            std::copy(payload, payload + 6, c.payload);
            c.site_a = site_of(n.end_a);
            c.site_b = site_of(n.end_b);
            c.tag_from = n.end_a.tag;
            c.segment_from = signed_segment(n.end_a);
            c.tag_to = n.end_b.tag;
            c.segment_to = signed_segment(n.end_b);
            p.cards.push_back(c);
        }
    }

    // --- `_solver_for` -----------------------------------------------------
    engine.solver_arguments(d, p, has_ground);
    return p;
}

// One run through `_prepare` (or `serve_runs`' reuse): its outcome.
RunOutcome run_one(const Deck &d, const SeamEngine &engine, SeamResult &r,
                   long long *shared_with) {
    RunOutcome o;
    std::string declined;
    std::string why = scope_refusal(d, declined);
    if (!declined.empty()) {
        o.kind = RunOutcome::declined;
        o.message = declined;
        return o;
    }
    if (!why.empty()) {
        o.kind = RunOutcome::refused;
        o.message = why;
        return o;
    }
    if (shared_with != nullptr && *shared_with >= 0) {
        const Prepared &prev = r.prepared[static_cast<size_t>(*shared_with)];
        // `frozenset(source.at for source in deck.sources)` against the
        // prepared run's
        std::set<Node, NodeLess> a(prev.source_sites.begin(), prev.source_sites.end()), b;
        for (const Source &s : d.sources) b.insert(s.at);
        bool same = a.size() == b.size();
        if (same)
            for (auto ia = a.begin(), ib = b.begin(); ia != a.end(); ++ia, ++ib)
                if (!same_node(*ia, *ib)) same = false;
        if (same) {
            o.kind = RunOutcome::shared;
            o.prepared_index = *shared_with;
            return o;
        }
    }
    try {
        Prepared p = prepare(d, engine);
        // The solver's constructor and `compute_port_solution`'s front half:
        // a NotImplementedError is `_prepare`'s refusal, and so is a buried
        // plan's grazing-floor ValueError (`_refuse_if_grazing`); anything
        // else escapes the seam.
        const SeamEngine::Built built = engine.build(p);
        if (built.kind == SeamEngine::Built::refused || built.kind == SeamEngine::Built::raised) {
            const bool refused = built.kind == SeamEngine::Built::refused ||
                                 (built.error_kind == "ValueError" &&
                                  (names_an_end_in_the_plane(built.message) || names_a_grazing_floor(built.message)));
            o.kind = refused ? RunOutcome::refused : RunOutcome::raised;
            o.error_kind = built.error_kind;
            o.message = built.message;
            return o;
        }
        if (built.unsolved) {
            p.unsolved = true;
            r.prepared.push_back(std::move(p));
        }
        if (built.kind == SeamEngine::Built::declined) throw Declined{built.message};
        o.kind = RunOutcome::prepared;
        o.prepared_index = static_cast<long long>(r.prepared.size());
        r.prepared.push_back(std::move(p));
        if (shared_with != nullptr) *shared_with = o.prepared_index;
    } catch (const Refusal &e) {
        o.kind = RunOutcome::refused;
        o.message = e.message;
    } catch (const Declined &e) {
        o.kind = RunOutcome::declined;
        o.message = e.reason;
    } catch (const Raised &e) {
        o.kind = RunOutcome::raised;
        o.error_kind = e.kind;
        o.message = e.message;
    }
    return o;
}

}  // namespace

// `_split_notes`: the printout's one line per card split at z = 0
// (momwire#1281), in the deck's own tag and segment numbering.
std::vector<std::string> split_notes(const Deck &d) {
    std::vector<std::string> notes;
    const std::vector<PlaneCrossing> cs = plane_crossings(d);
    const auto segments = [](long long a, long long b) {
        return a == b ? "SEGMENT " + std::to_string(a)
                      : "SEGMENTS " + std::to_string(a) + "-" + std::to_string(b);
    };
    for (const Wire &w : d.wires) {
        const PlaneCrossing *c = crossing_for(cs, w.tag);
        if (c == nullptr) continue;
        const long long n = w.segment_count.i64();
        const bool below_first = w.end1[2] < 0.0;
        const std::string first = below_first ? "BELOW" : "ABOVE", second = below_first ? "ABOVE" : "BELOW";
        const std::string tag = w.tag.str();
        if (c->node >= 0) {
            const long long k = c->node;
            notes.push_back("   WIRE " + tag + " CROSSES Z = 0 AT NODE " + std::to_string(k) +
                            ": SPLIT THERE INTO " + segments(1, k) + " " + first + " AND " +
                            segments(k + 1, n) + " " + second + " (momwire#1281).");
            continue;
        }
        const long long s = c->segment + 1;
        double pa[3], pb[3];
        grid_point(w, n, s - 1, pa);
        grid_point(w, n, s, pb);
        const double centre_z = 0.5 * (pa[2] + pb[2]);
        notes.push_back("   WIRE " + tag + " CROSSES Z = 0 INSIDE SEGMENT " + std::to_string(s) +
                        ": SPLIT THERE INTO " + segments(1, s) + " " + first + " AND " +
                        segments(s, n) + " " + second + ", SEGMENT " + std::to_string(s) +
                        " SOLVED AS TWO AND PRINTED AT ITS CENTRE, " +
                        (centre_z < 0.0 ? "BELOW" : "ABOVE") + " (momwire#1281).");
    }
    return notes;
}

SeamResult seam(const std::string &text, const SeamEngine &engine, bool open_end) {
    SeamResult r;
    engine.seam_done(r);
    StreamRead s = read_stream(text, open_end);
    r.chained = s.chained;
    r.route = SeamResult::served;
    auto stop = [&r](const RunOutcome &o) {
        if (o.kind == RunOutcome::refused) {
            r.route = SeamResult::refused;
        } else if (o.kind == RunOutcome::raised) {
            r.route = SeamResult::raised;
            r.error_kind = o.error_kind;
        } else {
            r.route = SeamResult::declined;
        }
        r.message = o.message;
    };
    for (const Answer &a : s.answers) {
        StructureOutcome so;
        so.read = a.kind;
        bool stopped = false;
        if (a.kind == Answer::refused || a.kind == Answer::raised) {
            RunOutcome o;
            o.kind = a.kind == Answer::refused ? RunOutcome::refused : RunOutcome::raised;
            o.message = a.message;
            o.error_kind = error_kind_name(a.error_kind);
            so.runs.push_back(o);
            stop(o);
            stopped = true;
        } else if (a.kind == Answer::sequence) {
            // A deck read as a program (momwire 0.79.2, served here since
            // momwire#1602): `_answer_sequence` parses each run's deck and
            // serves it at each frequency in force -- a run that starts a
            // loop (the first, or one carrying an FR) over its whole list,
            // any other at the last frequency the run before it solved --
            // stopping at the first refusal or escape.
            auto halt = [&](const RunOutcome &o) {
                so.runs.push_back(o);
                stop(o);
                stopped = true;
            };
            if (a.groups.empty()) {
                RunOutcome o;
                o.kind = RunOutcome::declined;
                o.message = "sequence";
                halt(o);
            }
            double last = 0.0;
            for (std::size_t g = 0; g < a.groups.size() && !stopped; g++) {
                const SequenceGroup &sg = a.groups[g];
                if (!sg.parsed.ok) {
                    RunOutcome o;
                    const bool refusal = sg.parsed.kind == ErrorKind::deck_error ||
                                         sg.parsed.kind == ErrorKind::serve_refusal;
                    o.kind = refusal ? RunOutcome::refused : RunOutcome::raised;
                    o.message = sg.parsed.message;
                    o.error_kind = error_kind_name(sg.parsed.kind);
                    halt(o);
                    break;
                }
                const Deck &d = sg.parsed.deck;
                std::vector<double> freqs;
                if (!sg.full) {
                    freqs.push_back(last);
                } else if (d.frequencies_too_many) {
                    RunOutcome o;
                    o.kind = RunOutcome::declined;
                    o.message = "stepping-fr-count";
                    halt(o);
                    break;
                } else if (!d.frequencies_mhz.empty()) {
                    freqs = d.frequencies_mhz;
                } else {
                    freqs.push_back(d.frequency_mhz);
                }
                for (double f : freqs) {
                    Deck step = d;
                    step.frequency_mhz = f;
                    RunOutcome o = run_one(step, engine, r, nullptr);
                    if (o.kind == RunOutcome::prepared) r.prepared[static_cast<std::size_t>(o.prepared_index)].sweep_shared = true;
                    so.runs.push_back(o);
                    so.steps.emplace_back(g, f);
                    if (o.kind != RunOutcome::prepared) {
                        stop(o);
                        stopped = true;
                        break;
                    }
                }
                last = freqs.back();
            }
        } else if (a.kind == Answer::stepped) {
            // A stepping FR (momwire#1508): `_answer` serves
            // `replace(deck, frequency_mhz=f)` for each frequency in turn,
            // each through the one-point `_prepare` (the sweep state Python
            // shares between them moves no byte, `Prepared::sweep_shared`),
            // stopping at the
            // first refusal or escape.
            if (a.deck.frequencies_too_many) {
                RunOutcome o;
                o.kind = RunOutcome::declined;
                o.message = "stepping-fr-count";
                so.runs.push_back(o);
                stop(o);
                stopped = true;
            } else {
                for (double f : a.deck.frequencies_mhz) {
                    Deck step = a.deck;
                    step.frequency_mhz = f;
                    RunOutcome o = run_one(step, engine, r, nullptr);
                    if (o.kind == RunOutcome::prepared) r.prepared[static_cast<std::size_t>(o.prepared_index)].sweep_shared = true;
                    so.runs.push_back(o);
                    if (o.kind != RunOutcome::prepared) {
                        stop(o);
                        stopped = true;
                        break;
                    }
                }
            }
        } else if (a.kind == Answer::single) {
            RunOutcome o = run_one(a.deck, engine, r, nullptr);
            so.runs.push_back(o);
            if (o.kind != RunOutcome::prepared) {
                stop(o);
                stopped = true;
            }
        } else {
            long long shared = -1;
            for (const Deck &run : a.runs) {
                RunOutcome o = run_one(run, engine, r, &shared);
                so.runs.push_back(o);
                if (o.kind != RunOutcome::prepared && o.kind != RunOutcome::shared) {
                    stop(o);
                    stopped = true;
                    break;
                }
            }
        }
        r.structures.push_back(std::move(so));
        if (stopped) break;
    }
    r.stream = std::move(s);
    engine.seam_done(r);
    return r;
}

}  // namespace nec5
}  // namespace mw
