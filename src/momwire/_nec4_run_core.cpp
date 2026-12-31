// The NEC-4.2 slot's run half in C++ (see `_nec4_run_core.h`). Each function
// names the Python it copies; numpy's arithmetic is written out per element
// in numpy's order (`nec5::replay`'s fused array product and reciprocal-
// scaled quotient), numpy's scalar complex product unfused, CPython's
// complex arithmetic as `_Py_c_prod` / `_Py_c_quot`.

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

#include "_nec4_run_core.h"
#include "_point_gap_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <array>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace mw {
namespace nec4 {

namespace {

typedef long long ll;
typedef std::complex<double> cd;
namespace rp = nec5::replay;

const double kPi = 3.141592653589793;
const double kCLight = 299792458.0;        // momwire._constants.C_LIGHT
// `deck._networks._LINE_WAVELENGTH_SCALE` (momwire#2239): NEC_C_MHZ_M * 1e6 / C_LIGHT
const double kLineWavelengthScale = 299.8 * 1e6 / kCLight;
const double kCMhzM = 299.8;               // _nec4._C_MHZ_M
const double kChargeResidualFloor = 1e-8;  // portal._CHARGE_RESIDUAL_FLOOR
const double kCurrentResidualFloor = 1e-13;  // portal._CURRENT_RESIDUAL_FLOOR
const double kSmin = 1e-3;                 // deck._nec2_geometry._SMIN

[[noreturn]] void decline(const std::string &m) { throw Declined(m); }

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// numpy's array arithmetic
cd cm(cd a, cd b) { return rp::np_cmul(a, b); }
cd cdiv(cd a, cd b) { return rp::np_cdiv(a, b); }
cd cadd(cd a, cd b) { return cd(a.real() + b.real(), a.imag() + b.imag()); }
// numpy's SCALAR complex product (`cdouble_ctype_multiply`): never fused
cd scmul(cd a, cd b) {
    return cd(a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real());
}
// CPython 3.12's complex arithmetic
cd py_mul(cd a, cd b) {
    return cd(a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real());
}
cd py_div(cd a, cd b) {
    const double abs_breal = b.real() < 0 ? -b.real() : b.real();
    const double abs_bimag = b.imag() < 0 ? -b.imag() : b.imag();
    if (abs_breal >= abs_bimag) {
        if (abs_breal == 0.0) decline("a complex division by zero (the reference raises)");
        const double ratio = b.imag() / b.real();
        const double denom = b.real() + b.imag() * ratio;
        return cd((a.real() + a.imag() * ratio) / denom, (a.imag() - a.real() * ratio) / denom);
    }
    if (abs_bimag >= abs_breal) {
        const double ratio = b.real() / b.imag();
        const double denom = b.real() * ratio + b.imag();
        return cd((a.real() * ratio + a.imag()) / denom, (a.imag() * ratio - a.real()) / denom);
    }
    decline("a complex division by NaN");
}
cd py_add(cd a, cd b) { return cd(a.real() + b.real(), a.imag() + b.imag()); }

// CPython's `math.atan2` (`m_atan2`: its special cases, then libm) and
// `math.degrees` (`x * (180 / pi)`), as the NEC-5 printout core spells them
double py_atan2(double y, double x) {
    const double pi = 3.141592653589793;
    if (std::isnan(x) || std::isnan(y)) return std::numeric_limits<double>::quiet_NaN();
    if (std::isinf(y)) {
        if (std::isinf(x)) {
            if (std::copysign(1., x) == 1.) return std::copysign(0.25 * pi, y);
            return std::copysign(0.75 * pi, y);
        }
        return std::copysign(0.5 * pi, y);
    }
    if (std::isinf(x) || y == 0.) {
        if (std::copysign(1., x) == 1.) return std::copysign(0., y);
        return std::copysign(pi, y);
    }
    return std::atan2(y, x);
}
double py_degrees(double x) { return (180.0 / 3.141592653589793) * x; }

// `numpy.linalg.solve(a, b)` for a square C-ordered `a` and a vector `b`:
// both copied to Fortran order and one zgesv (numpy's ILP64 LAPACK); with a
// host table, `_lapack.solve_stacked`'s getrf + getrs on the host's library.
// A singular block is numpy's LinAlgError: declined.
std::vector<cd> np_solve(const nec5::NumpyLinalg &np, const nec5::CMat &a, const std::vector<cd> &b) {
    const nec5::np_int n = a.rows, nrhs = 1;
    std::vector<cd> af(static_cast<std::size_t>(n * n));
    for (nec5::np_int j = 0; j < n; j++)
        for (nec5::np_int i = 0; i < n; i++) af[static_cast<std::size_t>(i + j * n)] = a.at(i, j);
    std::vector<cd> x(b);
    if (np.host.zgemm != nullptr && n > 0) {
        if (n > std::numeric_limits<int>::max()) decline("a solve past the LP64 host's int range");
        int ni = static_cast<int>(n), one = 1, info = 0;
        std::vector<int> ipiv(static_cast<std::size_t>(n));
        np.host.getrf(&ni, &ni, af.data(), &ni, ipiv.data(), &info);
        if (info != 0) decline("a singular drive block (the host route raises)");
        char trans = 'N';
        np.host.getrs(&trans, &ni, &one, af.data(), &ni, ipiv.data(), x.data(), &ni, &info);
        if (info != 0) decline("the host's getrs refused an argument");
        return x;
    }
    if (np.zgesv == nullptr) decline("no LAPACK for the drive block");
    std::vector<nec5::np_int> ipiv(static_cast<std::size_t>(n > 0 ? n : 1));
    const nec5::np_int lda = std::max<nec5::np_int>(n, 1), ldb = lda;
    nec5::np_int info = 0;
    np.zgesv(&n, &nrhs, af.data(), &lda, ipiv.data(), x.data(), &ldb, &info);
    if (info != 0) decline("a singular drive block (the reference raises)");
    return x;
}

// `_vec3.norm3` of one 3-vector (math.sqrt over Python floats)
double norm3(const double *v) { return std::sqrt((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]); }
double norm3(const Point3 &v) { return norm3(v.data()); }

// `value_row`
ValueRow value_row(ll number, ll tag, const double centre[3], double length, cd value, bool end = false) {
    ValueRow r;
    r.number = number;
    r.tag = tag;
    for (int c = 0; c < 3; c++) r.centre[c] = centre[c];
    r.length = length;
    r.real = value.real();
    r.imag = value.imag();
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) decline("a non-finite table value");
    r.magnitude = std::hypot(value.real(), value.imag());
    r.phase_deg = r.magnitude != 0.0 ? py_degrees(py_atan2(value.imag(), value.real())) : 0.0;
    r.end = end;
    return r;
}

ll i64(const nec5::Int &v) {
    if (!v.fits_i64()) decline("an integer past 64 bits");
    return v.i64();
}

// --- the structure's tables --------------------------------------------------

struct Tables {
    const PortalDeck *deck = nullptr;
    const BuildTables *bt = nullptr;
    std::vector<ll> wire_first;  // per structure wire, its first segment (0-based)
    std::vector<std::pair<ll, ll>> connections;
    std::vector<std::vector<ll>> junctions;
};

// `_segment_end_nodes(wires)`: the nodes in first-seen order, each its
// signed segment ends (-n at a segment's start, +n at its end).
struct EndNodes {
    std::vector<std::vector<ll>> members;  // in `order`
    std::map<std::vector<double>, std::size_t> index;
};

std::vector<double> node_key(const double p[3]) {
    std::vector<double> k(3);
    for (int c = 0; c < 3; c++) {
        const double q = p[c] / 1e-9;
        if (!std::isfinite(q)) decline("a non-finite node coordinate");
        k[static_cast<std::size_t>(c)] = std::nearbyint(q);  // round(): half to even
        if (k[static_cast<std::size_t>(c)] == 0.0) k[static_cast<std::size_t>(c)] = 0.0;
    }
    return k;
}

// a segment's end points as numpy writes them: p1 + k * step
void segment_point(const GeometryWire &w, ll k, double out[3]) {
    for (int c = 0; c < 3; c++) {
        const double step = (w.p2[c] - w.p1[c]) / static_cast<double>(w.n_seg);
        out[c] = w.p1[c] + static_cast<double>(k) * step;
    }
}

EndNodes end_nodes(const std::vector<GeometryWire> &wires) {
    EndNodes e;
    ll n = 0;
    for (const GeometryWire &w : wires)
        for (ll k = 0; k < w.n_seg; k++) {
            n++;
            double a[3], b[3];
            segment_point(w, k, a);
            segment_point(w, k + 1, b);
            const std::pair<const double *, ll> pts[2] = {{a, -n}, {b, n}};
            for (const auto &pt : pts) {
                const std::vector<double> key = node_key(pt.first);
                auto it = e.index.find(key);
                if (it == e.index.end()) {
                    it = e.index.emplace(key, e.members.size()).first;
                    e.members.emplace_back();
                }
                e.members[it->second].push_back(pt.second);
            }
        }
    return e;
}

std::vector<ll> by_abs(std::vector<ll> v) {
    std::stable_sort(v.begin(), v.end(), [](ll x, ll y) { return std::llabs(x) < std::llabs(y); });
    return v;
}

Tables tables_of(const StructureSeam &ss, const StructureBuild &sb) {
    Tables t;
    t.deck = &ss.deck;
    t.bt = &sb.tables;
    const std::vector<GeometryWire> &wires = ss.deck.structure.wires;
    ll first = 0;
    for (const GeometryWire &w : wires) {
        t.wire_first.push_back(first);
        first += w.n_seg;
    }
    const EndNodes e = end_nodes(wires);
    // `_connection_data(wires, interpolates)`
    const bool interpolates = ss.deck.ground_plane_interpolates;
    ll idx = 0;
    for (const GeometryWire &w : wires) {
        double step[3];
        for (int c = 0; c < 3; c++) step[c] = (w.p2[c] - w.p1[c]) / static_cast<double>(w.n_seg);
        const double slen = norm3(step) * kSmin;
        for (ll k = 0; k < w.n_seg; k++) {
            idx++;
            double a[3], b[3];
            segment_point(w, k, a);
            segment_point(w, k + 1, b);
            const std::vector<ll> &here = e.members[e.index.at(node_key(a))];
            const std::vector<ll> &there = e.members[e.index.at(node_key(b))];
            ll i_minus = 0, i_plus = 0;
            for (ll m : here)
                if (std::llabs(m) != idx) {
                    i_minus = m;
                    break;
                }
            for (ll m : there)
                if (std::llabs(m) != idx) {
                    i_plus = -m;
                    break;
                }
            if (interpolates) {
                if (std::fabs(a[2]) <= slen) i_minus = idx;
                if (std::fabs(b[2]) <= slen) i_plus = idx;
            }
            t.connections.push_back({i_minus, i_plus});
        }
    }
    // `_connections`: NEC-4.2's rule at a junction
    for (const std::vector<ll> &members : e.members) {
        if (members.size() < 3) continue;
        const std::vector<ll> ring = by_abs(members);
        for (std::size_t k = 0; k < ring.size(); k++) {
            const ll member = ring[k];
            const ll following = ring[(k + 1) % ring.size()];
            const std::size_t number = static_cast<std::size_t>(std::llabs(member));
            auto &cx = t.connections[number - 1];
            if (member < 0)
                cx.first = following;
            else
                cx.second = -following;
        }
    }
    for (const std::vector<ll> &members : e.members)
        if (members.size() >= 3) t.junctions.push_back(by_abs(members));
    return t;
}

// `Nec2Structure.locate(tag, seg)` then `DeckSolver.global_segment`
ll global_segment(const std::vector<GeometryWire> &wires, const nec5::Int &tag, const nec5::Int &seg_in) {
    const nec5::Int one(1);
    const nec5::Int seg = seg_in < one ? one : seg_in;
    nec5::Int acc(0);
    ll before = 0;
    for (const GeometryWire &w : wires) {
        if (!tag.is_zero() && w.tag != tag) {
            before += w.n_seg;
            continue;
        }
        if (acc + nec5::Int(w.n_seg) >= seg) return before + i64(seg - acc);
        acc = acc + nec5::Int(w.n_seg);
        before += w.n_seg;
    }
    decline("a source address out of range (the reference raises)");
}

// `deck._nec2_geometry._planes`: GX's I2 digits, X, Y, Z, as Python's floor
// division and modulo read them.
std::array<bool, 3> gx_planes(const nec5::Card &card) {
    const ll code = i64(card.i(1));
    auto floordiv = [](ll a, ll b) { return a / b - ((a % b != 0) && ((a < 0) != (b < 0))); };
    auto pymod = [](ll a, ll b) { return ((a % b) + b) % b; };
    return {pymod(floordiv(code, 100), 10) != 0, pymod(floordiv(code, 10), 10) != 0, pymod(code, 10) != 0};
}

// `_symmetry(deck)`: (cell segments, SYMMETRY FLAG, planes), zeros for none.
void symmetry_of(const PortalDeck &deck, ll &cell, ll &flag, ll &planes) {
    cell = flag = planes = 0;
    if (!deck.structure.has_symmetry) return;
    const nec5::Card *last = nullptr;
    for (const nec5::Card &card : deck.geometry)
        if (card.mnemonic == "GX") last = &card;
    if (last == nullptr) decline("a live symmetry with no GX card (the reference raises)");
    const std::array<bool, 3> p = gx_planes(*last);
    cell = deck.structure.cell_segments;
    flag = p[2] ? 2 : 1;
    planes = static_cast<ll>(p[0]) + static_cast<ll>(p[1]) + static_cast<ll>(p[2]);
}

// `_wire_rows(deck)`
std::vector<WireTableRow> wire_rows(const PortalDeck &deck) {
    std::vector<WireTableRow> rows;
    ll first = 1, number = 0;
    // the structure so far as (tag, segments) per wire, for a GM's block
    // (`_nec4._wire_rows`, momwire#1694)
    std::vector<std::pair<ll, ll>> built;
    for (const nec5::Card &card : deck.geometry) {
        WireTableRow r;
        if (card.mnemonic == "GX") {
            r.kind = WireTableRow::reflect;
            const std::array<bool, 3> p = gx_planes(card);
            for (int c = 0; c < 3; c++) r.planes[c] = p[static_cast<std::size_t>(c)];
            r.tag_increment = i64(card.i(0));
            rows.push_back(r);
            for (bool on : p)
                if (on) first = (first - 1) * 2 + 1;
            // `_nec2_geometry._gx`: Z, then Y, then X, the increment doubling
            ll iti = i64(card.i(0));
            for (int c = 2; c >= 0; c--)
                if (p[static_cast<std::size_t>(c)]) {
                    const std::size_t n = built.size();
                    for (std::size_t k = 0; k < n; k++)
                        built.emplace_back(built[k].first ? built[k].first + iti : 0, built[k].second);
                    iti *= 2;
                }
            continue;
        }
        if (card.mnemonic == "GS") {
            r.kind = WireTableRow::scale;
            r.factor = card.f(2);
            rows.push_back(r);
            continue;
        }
        if (card.mnemonic == "GM") {
            r.kind = WireTableRow::move;
            r.tag_increment = i64(card.i(0));
            r.copies = i64(card.i(1));
            for (int c = 0; c < 3; c++) {
                r.rotation_deg[c] = card.f(2 + c);
                r.translation[c] = card.f(5 + c);
            }
            const double f8 = card.f(8) + 0.5;
            if (!std::isfinite(f8) || std::fabs(f8) >= 9.2e18) decline("a GM first-tag field past 64 bits");
            r.first_tag = static_cast<ll>(std::trunc(f8));
            r.move_segments = first - 1;
            rows.push_back(r);
            // `_nec2_geometry._gm`: the block from the first wire carrying ITS
            const ll its = r.first_tag, itgi = r.tag_increment;
            std::size_t start = 0;
            if (its > 0)
                for (std::size_t k = 0; k < built.size(); k++)
                    if (built[k].first == its) {
                        start = k;
                        break;
                    }
            std::vector<std::pair<ll, ll>> block(built.begin() + static_cast<std::ptrdiff_t>(start), built.end());
            for (ll rep = 0; rep < r.copies; rep++) {
                for (auto &w : block) w.first = w.first ? w.first + itgi : 0;
                built.insert(built.end(), block.begin(), block.end());
                for (const auto &w : block) first += w.second;
            }
            continue;
        }
        if (card.mnemonic != "GW" && card.mnemonic != "GA" && card.mnemonic != "GH" &&
            card.mnemonic != "CW")
            continue;
        number++;
        const ll n_seg = i64(card.i(1));
        const ll last = first + n_seg - 1;
        built.emplace_back(i64(card.i(0)), n_seg);
        r.number = number;
        r.segments = n_seg;
        r.first = first;
        r.last = last;
        r.tag = i64(card.i(0));
        if (card.mnemonic == "GA") {
            r.kind = WireTableRow::arc;
            r.arc_radius = card.f(2);
            r.angle1_deg = card.f(3);
            r.angle2_deg = card.f(4);
            r.radius = card.f(5);
        } else if (card.mnemonic == "GH") {
            r.kind = WireTableRow::helix;
            r.turns = card.f(2);
            r.length = card.f(3);
            r.helix_radii[0] = card.f(4);
            r.helix_radii[1] = card.f(5);
            r.wire_radii[0] = card.f(6);
            r.wire_radii[1] = card.f(7);
            r.wire_length = helix_wire_length(card);
        } else {
            r.kind = card.mnemonic == "CW" ? WireTableRow::catenary : WireTableRow::wire;
            for (int c = 0; c < 3; c++) {
                r.end1[c] = card.f(2 + c);
                r.end2[c] = card.f(5 + c);
            }
            r.radius = card.f(8);
            if (card.mnemonic == "CW") {
                r.icat = i64(card.i(9));
                r.rhm = card.f(10);
                r.zm = card.f(11);
                catenary_lengths(card, &r.length, &r.wire_length);
            }
        }
        rows.push_back(r);
        first += n_seg;
    }
    return rows;
}

// `_load_row(card)`
PrintLoadRow load_row(const nec5::Card &card) {
    PrintLoadRow r;
    const ll kind = i64(card.i(0));
    r.tag = i64(card.i(1));
    r.node_from = i64(card.i(2));
    ll last = i64(card.i(3));
    if (last == 0) last = r.node_from;
    r.node_thru = last;
    auto truthy = [](double x) { return x != 0.0; };  // `x or None` (NaN is truthy)
    if (kind == 4) {
        r.has_resistance = true;
        r.resistance = card.f(4);
        if (card.f(5) != 0.0) {
            r.has_reactance = true;
            r.reactance = card.f(5);
        }
        return r;
    }
    if (kind == 5) {
        r.has_conductivity = true;
        r.conductivity = card.f(4);
        r.kind = "WIRE";
        return r;
    }
    static const char *names[] = {"SERIES", "PARALLEL", "SERIES (PER METER)", "PARALLEL (PER METER)"};
    if (kind < 0 || kind > 3) decline("an LD type this copy does not name");
    if (truthy(card.f(4))) {
        r.has_resistance = true;
        r.resistance = card.f(4);
    }
    if (truthy(card.f(5))) {
        r.has_inductance = true;
        r.inductance = card.f(5);
    }
    if (truthy(card.f(6))) {
        r.has_capacitance = true;
        r.capacitance = card.f(6);
    }
    r.kind = names[kind];
    return r;
}

// `DeckSolver._load_impedances(omega, group_index)`
std::vector<cd> load_impedances(const BuildTables &bt, ll n_ports, double omega, ll group_index) {
    std::vector<cd> z(static_cast<std::size_t>(n_ports), cd(0.0, 0.0));
    const std::vector<ll> *live = nullptr;
    for (const auto &g : bt.group_loads)
        if (g.first == group_index) live = &g.second;
    if (live == nullptr) return z;
    const cd jw = py_mul(cd(0.0, 1.0), cd(omega, 0.0));  // 1j * omega
    for (ll k : *live) {
        const auto &ml = bt.model_loads.at(static_cast<std::size_t>(k));
        if (ml.first < 0) decline("a load with no port");
        const LoadSpec &ld = ml.second;
        cd add;
        if (ld.kind == "fixed") {
            add = cd(ld.r, ld.x);
        } else if (ld.kind == "parallel") {
            // all three zero refuses in the reader (`ld_rlc_refusal`); y == 0
            // below is then an exact L-C cancellation, kept as the portal has it
            if (ld.r == 0.0 && ld.l == 0.0 && ld.c == 0.0)
                decline("an all-zero parallel load (the reference raises)");
            cd y(0.0, 0.0);
            if (ld.r != 0.0) y = py_add(y, cd(1.0 / ld.r, 0.0));
            if (ld.l != 0.0) y = py_add(y, py_div(cd(1.0, 0.0), py_mul(jw, cd(ld.l, 0.0))));
            if (ld.c != 0.0) y = py_add(y, py_mul(jw, cd(ld.c, 0.0)));
            add = (y.real() != 0.0 || y.imag() != 0.0) ? py_div(cd(1.0, 0.0), y) : cd(0.0, 0.0);
        } else {
            // `_series_rlc_impedance(r or None, l or None, c or None, omega)`
            cd s(0.0, 0.0);
            if (ld.r != 0.0) s = cd(s.real() + ld.r, s.imag() + 0.0);
            if (ld.l != 0.0) s = py_add(s, py_mul(jw, cd(ld.l, 0.0)));
            if (ld.c != 0.0) s = py_add(s, py_div(cd(1.0, 0.0), py_mul(jw, cd(ld.c, 0.0))));
            add = s;
        }
        cd &slot = z.at(static_cast<std::size_t>(ml.first));
        slot = cd(slot.real() + add.real(), slot.imag() + add.imag());
    }
    return z;
}

// `portal.ld_card_segments(card, segments)` (momwire#1814): the global
// segment numbers an LD card names, a THRU of 0 being FROM alone
std::set<ll> ld_card_segments(const nec5::Card &card, const std::vector<SegmentRow> &segments) {
    const Int tag = card.i(1), first = card.i(2);
    const Int last = card.i(3).is_zero() ? first : card.i(3);
    std::set<ll> hits;
    ll count = 0;
    for (const SegmentRow &seg : segments) {
        if (!tag.is_zero()) {
            if (!(seg.tag == tag)) continue;
            count++;
            if (!first.is_zero() && !(first <= Int(count) && Int(count) <= last)) continue;
        } else if (!first.is_zero() && !(first <= Int(seg.number) && Int(seg.number) <= last)) {
            continue;
        }
        hits.insert(seg.number);
    }
    return hits;
}

// `DeckSolver.loaded_twice(group_index, cards)` (momwire#1807, momwire#1814):
// two loads in force at one position share one port, so a repeated port is a
// stacked pair (no nec4 basis carries its loads natively, so every load has a
// port); a wire material (LD 2, 3, 5) is no port, so `material_loaded_twice`
// reads it off the group's LD cards
bool loaded_twice(const BuildTables &bt, ll group_index, const std::vector<nec5::Card> &cards) {
    for (const auto &g : bt.group_loads) {
        if (g.first != group_index) continue;
        std::set<ll> seen;
        for (ll k : g.second)
            if (!seen.insert(bt.model_loads.at(static_cast<std::size_t>(k)).first).second) return true;
    }
    std::vector<std::pair<bool, std::set<ll>>> named;
    for (const nec5::Card &card : cards) {
        const Int t = card.i(0);
        if (t == Int(-1)) continue;
        if (!(card.f(4) != 0.0 || card.f(5) != 0.0 || card.f(6) != 0.0)) continue;
        named.push_back({t == Int(2) || t == Int(3) || t == Int(5), ld_card_segments(card, bt.segments)});
    }
    for (std::size_t i = 0; i < named.size(); i++)
        for (std::size_t j = i + 1; j < named.size(); j++) {
            if (!named[i].first && !named[j].first) continue;
            for (ll s : named[i].second)
                if (named[j].second.count(s)) return true;
        }
    return false;
}

// `portal._wire_arc_at_knot` / the knot walk `_element_match` and
// `element_currents` share: per solver polyline, its knots (numpy's
// linspace per edge, the first knot of each later edge dropped).
std::vector<double> knots_of(const std::vector<Point3> &poly, const std::vector<ll> &npe) {
    std::vector<double> knots;
    for (std::size_t e = 0; e < npe.size(); e++) {
        std::vector<double> seg;
        rp::linspace3(poly[e].data(), poly[e + 1].data(), npe[e] + 1, seg);
        knots.insert(knots.end(), seg.begin() + (e == 0 ? 0 : 3), seg.end());
    }
    return knots;
}
std::vector<double> arc_at_knot(const std::vector<double> &knots) {
    const std::size_t n = knots.size() / 3;
    std::vector<double> arc(n, 0.0);
    double run = 0.0;
    for (std::size_t q = 1; q < n; q++) {
        double d[3];
        for (int c = 0; c < 3; c++) d[c] = knots[3 * q + c] - knots[3 * (q - 1) + c];
        run = run + norm3(d);  // np.cumsum: sequential
        arc[q] = run;
    }
    return arc;
}

// The structure's solver polylines, as `RunEngine` numbers them.
struct Walk {
    std::vector<std::vector<double>> knots;  // per polyline
    std::vector<std::vector<double>> mids, dirs;
    std::vector<std::size_t> offset;         // first element of each polyline
    std::size_t n_elements = 0;
};

Walk walk_of(const SolverArgs &args) {
    Walk w;
    for (std::size_t p = 0; p < args.wires.size(); p++) {
        w.knots.push_back(knots_of(args.wires[p], args.n_per_edge[p]));
        const std::vector<double> &k = w.knots.back();
        const std::size_t n = k.size() / 3;
        w.offset.push_back(w.n_elements);
        std::vector<double> mid, dir;
        for (std::size_t q = 0; q + 1 < n; q++)
            for (int c = 0; c < 3; c++) {
                mid.push_back(0.5 * (k[3 * (q + 1) + c] + k[3 * q + c]));
                dir.push_back(k[3 * (q + 1) + c] - k[3 * q + c]);
            }
        w.n_elements += n - 1;
        w.mids.push_back(mid);
        w.dirs.push_back(dir);
    }
    return w;
}

// `DeckSolver._element_match(solver)`: the element nearest each NEC
// segment's centre among those aligned with it. The alignment test reads
// `unit_s @ unit_e.T`, numpy's real matmul: (M, 3) C-ordered by the (3, E)
// transposed view of a C-ordered (E, 3), which numpy hands to
// `cblas_dgemm(RowMajor, NoTrans, Trans, M, E, 3, 1, unit_s, 3, unit_e, 3,
// 0, out, E)` (both operands blasable, neither a vector); a single segment or
// element would take numpy's gemv route, which this copy declines.
std::vector<std::size_t> element_match(const Walk &w, const BuildTables &bt, const nec5::NumpyLinalg &np) {
    std::vector<const double *> mid, dir;
    for (std::size_t p = 0; p < w.mids.size(); p++)
        for (std::size_t q = 0; q < w.mids[p].size() / 3; q++) {
            mid.push_back(&w.mids[p][3 * q]);
            dir.push_back(&w.dirs[p][3 * q]);
        }
    const std::size_t E = mid.size(), M = bt.segments.size();
    if (E < 2 || M < 2) decline("an element match numpy reads by gemv");
    if (np.dgemm == nullptr) decline("no real BLAS for the element match");
    std::vector<double> unit_e(3 * E), unit_s(3 * M);
    for (std::size_t e = 0; e < E; e++) {
        const double n = std::max(norm3(dir[e]), 1e-30);
        for (int c = 0; c < 3; c++) unit_e[3 * e + static_cast<std::size_t>(c)] = dir[e][c] / n;
    }
    for (std::size_t i = 0; i < M; i++) {
        const Point3 &d = bt.segments[i].direction;
        const double n = std::max(norm3(d), 1e-30);
        for (int c = 0; c < 3; c++) unit_s[3 * i + static_cast<std::size_t>(c)] = d[static_cast<std::size_t>(c)] / n;
    }
    std::vector<double> dots(M * E);
    np.dgemm(101, 111, 112, static_cast<nec5::np_int>(M), static_cast<nec5::np_int>(E), 3, 1.0, unit_s.data(), 3,
             unit_e.data(), 3, 0.0, dots.data(), static_cast<nec5::np_int>(E));
    std::vector<std::size_t> nearest;
    for (std::size_t i = 0; i < M; i++) {
        const SegmentRow &s = bt.segments[i];
        double best = std::numeric_limits<double>::infinity(), best_d2 = best;
        std::size_t arg = 0, arg_d2 = 0;
        bool any = false;
        for (std::size_t e = 0; e < E; e++) {
            const double dx = s.centre[0] - mid[e][0], dy = s.centre[1] - mid[e][1], dz = s.centre[2] - mid[e][2];
            const double d2 = (dx * dx + dy * dy) + dz * dz;  // (...)**2 .sum(axis=2)
            if (std::isnan(d2) || std::isnan(dots[i * E + e])) decline("a non-finite element match");
            if (std::fabs(dots[i * E + e]) >= 0.5) {
                any = true;
                if (d2 < best) {
                    best = d2;
                    arg = e;
                }
            }
            if (d2 < best_d2) {
                best_d2 = d2;
                arg_d2 = e;
            }
        }
        nearest.push_back(any ? arg : arg_d2);
    }
    return nearest;
}

struct RunResult {
    std::vector<std::pair<ll, std::pair<ll, cd>>> driven;  // (port, (segment, volts))
    std::vector<cd> v_gap, v_applied, i_port, i_source, coeffs;
    std::vector<cd> segment_currents, segment_charges;
    double p_in = 0, p_structure = 0, p_radiated = 0, efficiency = 0, p_network = 0;
    double fill_seconds = 0, factor_seconds = 0, wavelength = 0;
    bool networked = false;  // a network reached the group (`reducer is not None`)
    std::vector<std::pair<ll, std::pair<ll, ll>>> network_points;  // (tag, (segment, port))
    std::size_t point = 0;
    bool pec = false;     // GN 1
    bool finite = false;  // GN 2 / GN 3 (the Sommerfeld half-space)
    double eps_r = 0, sigma = 0;
    // `_far_ground_card(deck)` and the group's second medium: the printout's
    // FAR FIELD GROUND PARAMETERS block, and over a ground the cliff every
    // RP reflects off (momwire#1607 B5d)
    bool has_far_field_ground = false;
    PrintFarFieldGround far_field_ground;
    bool cliff = false;
    rp::FarCliff far_cliff;
};

// The solver's own polylines (`solver.wires_polylines`,
// `n_per_edge_per_wire`): the operating point's wires with any dropped copy
// left out (momwire#1042).
SolverArgs solved_wires(const SolverArgs &args, const WireDedup *dd) {
    SolverArgs out;
    if (dd == nullptr) {
        out.wires = args.wires;
        out.n_per_edge = args.n_per_edge;
        return out;
    }
    for (ll w : dd->kept) {
        out.wires.push_back(args.wires.at(static_cast<std::size_t>(w)));
        out.n_per_edge.push_back(args.n_per_edge.at(static_cast<std::size_t>(w)));
    }
    return out;
}

// `element_currents`' walk in the CALLER's wires: a dropped copy walks its
// kept twin's polyline (reversed, with its edge counts, when it runs the
// other way) and reads no current (`WireDedup.to_input`); every other wire
// is its solved self. `solved[p]` is -1 for a copy.
void input_walk(const SolverArgs &args, const WireDedup *dd, std::vector<std::vector<Point3>> &polys,
                std::vector<std::vector<ll>> &npes, std::vector<ll> &solved) {
    polys = args.wires;
    npes = args.n_per_edge;
    solved.assign(args.wires.size(), -1);
    if (dd == nullptr) {
        for (std::size_t p = 0; p < solved.size(); p++) solved[p] = static_cast<ll>(p);
        return;
    }
    for (std::size_t i = 0; i < dd->kept.size(); i++) solved.at(static_cast<std::size_t>(dd->kept[i])) = static_cast<ll>(i);
    for (const WireDedup::Dropped &d : dd->removed) {
        const std::size_t r = static_cast<std::size_t>(d.copy), t = static_cast<std::size_t>(d.twin);
        polys.at(r) = args.wires.at(t);
        npes.at(r) = args.n_per_edge.at(t);
        if (d.reversed) {
            std::reverse(polys[r].begin(), polys[r].end());
            std::reverse(npes[r].begin(), npes[r].end());
        }
    }
}

struct Ctx {
    const StructureSeam *ss = nullptr;
    const StructureBuild *sb = nullptr;
    const Tables *t = nullptr;
    RunEngine *engine = nullptr;
    const nec5::NumpyLinalg *np = nullptr;
    // the NEC-2 portal's run (momwire#2065, `PortalSolve`): its GD card is a
    // far-field cliff only an RP 2 / RP 3 reads, never this slot's ground
    bool nec2 = false;
    // `_portal._advise_point_gaps`' memory (momwire#2496): this deck has
    // been told once
    bool point_gap_spoken = false;
    std::map<std::size_t, Walk> walks;
    std::map<std::size_t, std::vector<std::size_t>> matches;
    const Walk &walk(std::size_t point) {
        auto it = walks.find(point);
        if (it == walks.end())
            it = walks.emplace(point, walk_of(solved_wires(sb->points[point].args, engine->dedup(point)))).first;
        return it->second;
    }
    const std::vector<std::size_t> &match(std::size_t point) {
        auto it = matches.find(point);
        if (it == matches.end()) it = matches.emplace(point, element_match(walk(point), sb->tables, *np)).first;
        return it->second;
    }
};

std::size_t point_for(const StructureBuild &sb, double freq, bool ek, const Environment &env, bool nec2) {
    // GN 0 reaches the NEC-2 portal only (momwire#2065); the NEC-4.2 deck
    // refuses it before a run
    if (env.ground.kind == Ground::finite_fast && !nec2)
        decline("a reflection-coefficient ground (not the NEC-4.2 slot's)");
    for (std::size_t i = 0; i < sb.points.size(); i++)
        // the build's `same_ground`: a finite ground's point is its kind AND
        // its (eps_r, sigma), so a GN re-armed with new constants at a
        // frequency already solved takes its own point
        if (sb.points[i].frequency_mhz == freq && sb.points[i].extended_kernel_asked == ek &&
            sb.points[i].args.ground.kind == env.ground.kind &&
            (env.ground.kind != Ground::finite_fast && env.ground.kind != Ground::finite
                 ? true
                 : sb.points[i].args.ground.eps_r == env.ground.eps_r &&
                       sb.points[i].args.ground.sigma == env.ground.sigma))
            return i;
    decline("an operating point the build did not make");
}

// `DeckSolver._element_centres(solver)`: per solved wire, each element's
// centre arc, the mean of its two knots' arcs
std::vector<std::vector<double>> element_centres(const Walk &w) {
    std::vector<std::vector<double>> centres;
    for (const std::vector<double> &k : w.knots) {
        const std::vector<double> arc = arc_at_knot(k);
        std::vector<double> ce;
        for (std::size_t q = 0; q + 1 < arc.size(); q++) ce.push_back(0.5 * (arc[q] + arc[q + 1]));
        centres.push_back(ce);
    }
    return centres;
}

// `DeckSolver._segment_currents(solver, coeffs)`: the basis read at each
// element's centre (momwire#2240), not the mean of its two knots
std::vector<cd> segment_currents(Ctx &c, std::size_t point, const std::vector<cd> &coeffs) {
    const Walk &w = c.walk(point);
    const std::vector<std::size_t> &nearest = c.match(point);
    const std::vector<std::vector<double>> centres = element_centres(w);
    std::vector<cd> vals;
    std::vector<const double *> dirs;
    for (std::size_t p = 0; p < centres.size(); p++) {
        const std::vector<cd> at = c.engine->currents_at_arcs(point, coeffs, p, centres[p]);
        vals.insert(vals.end(), at.begin(), at.end());
        for (std::size_t q = 0; q < w.dirs[p].size() / 3; q++) dirs.push_back(&w.dirs[p][3 * q]);
    }
    if (vals.size() != dirs.size()) decline("an engine's knots that do not match the walk");
    std::vector<cd> out;
    const std::vector<SegmentRow> &segs = c.sb->tables.segments;
    for (std::size_t i = 0; i < segs.size(); i++) {
        const std::size_t j = nearest[i];
        const double *d = dirs[j];
        const Point3 &sd = segs[i].direction;
        // `dot3` of two 3-vectors: Python floats
        const double dot = (d[0] * sd[0] + d[1] * sd[1]) + d[2] * sd[2];
        const double sign = dot >= 0 ? 1.0 : -1.0;
        out.push_back(scmul(cd(sign, 0.0), vals[j]));
    }
    // `_CURRENT_RESIDUAL_FLOOR`: a zero's round-off prints 0+0j. np.max over
    // np.abs, so a NaN anywhere leaves the scale NaN and snaps nothing.
    double scale = 0.0;
    bool nan = false;
    for (const cd &v : out) {
        const double a = std::hypot(v.real(), v.imag());
        if (std::isnan(a)) nan = true;
        if (a > scale) scale = a;
    }
    if (!nan && scale > 0.0)
        for (cd &v : out)
            if (std::hypot(v.real(), v.imag()) < kCurrentResidualFloor * scale) v = cd(0.0, 0.0);
    return out;
}

// `DeckSolver._segment_charges(solver, coeffs, omega)`
std::vector<cd> segment_charges(Ctx &c, std::size_t point, const std::vector<cd> &coeffs, double omega) {
    const Walk &w = c.walk(point);
    const std::vector<std::size_t> &nearest = c.match(point);
    const std::vector<std::vector<double>> centres = element_centres(w);
    const std::vector<std::vector<cd>> slopes = c.engine->current_slopes(point, coeffs, centres);
    const cd jw = py_mul(cd(0.0, 1.0), cd(omega, 0.0));
    std::vector<cd> flat;
    for (const auto &s : slopes)
        for (const cd &v : s) flat.push_back(cdiv(cd(-v.real(), -v.imag()), jw));
    std::vector<cd> table;
    for (std::size_t i = 0; i < c.sb->tables.segments.size(); i++) table.push_back(flat.at(nearest[i]));
    double scale = 0.0;  // np.max(np.abs(table))
    bool first = true;
    for (const cd &v : table) {
        const double a = std::hypot(v.real(), v.imag());
        if (std::isnan(a)) decline("a non-finite charge");
        if (first || a > scale) scale = a;
        first = false;
    }
    if (scale > 0.0)
        for (cd &v : table)
            if (std::hypot(v.real(), v.imag()) < kChargeResidualFloor * scale) v = cd(0.0, 0.0);
    return table;
}

// `deck._networks.live_cards(model, plan, group)`: (card, (port a, port b))
// for every card in force at execute group `group`
struct LiveCard {
    const NetworkCard *card = nullptr;
    ll port_a = 0, port_b = 0;
};
std::vector<LiveCard> live_cards(const PortalDeck &deck, const PortPlan &plan, ll group) {
    std::vector<LiveCard> out;
    const std::vector<NetworkCard> &cards = deck.model.networks;
    for (std::size_t k = 0; k < cards.size() && k < plan.network_ports.size(); k++)
        if (group >= cards[k].first_group)
            out.push_back({&cards[k], plan.network_ports[k].first, plan.network_ports[k].second});
    return out;
}

// `_point_at(wire, arclength)` on a two-vertex DeckWire
std::array<double, 3> point_at(const DeckWire &w, double arclength) {
    const double *a = w.vertices[0], *b = w.vertices[1];
    const double length = py_dist(a, b);
    const double t = length != 0.0 ? arclength / length : 0.0;
    return {a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t};
}

// `card_branches(card, ...)`'s TL line: (z0, length, crossed), the zero-length
// rule measured between the two endpoint segment centres
void tl_line(const PortalDeck &deck, const NetworkCard &card, double &z0, double &length, bool &crossed) {
    const std::vector<DeckWire> &wires = deck.model.wires;
    z0 = std::fabs(card.payload[0]);
    crossed = card.payload[0] < 0.0;
    length = card.payload[1];
    if (length == 0.0) {
        if (card.wire_a < 0 || card.wire_b < 0 || static_cast<std::size_t>(card.wire_a) >= wires.size() ||
            static_cast<std::size_t>(card.wire_b) >= wires.size())
            decline("a network end on no wire");
        const std::array<double, 3> pa = point_at(wires[static_cast<std::size_t>(card.wire_a)], card.arclength_a);
        const std::array<double, 3> pb = point_at(wires[static_cast<std::size_t>(card.wire_b)], card.arclength_b);
        length = py_dist(pa.data(), pb.data());
    }
}

// the live cards as the network solve takes them (TL lengths resolved)
std::vector<nec5::SeamCard> seam_cards(const PortalDeck &deck, const std::vector<LiveCard> &live) {
    std::vector<nec5::SeamCard> out;
    for (const LiveCard &lc : live) {
        nec5::SeamCard sc;
        if (lc.card->kind == "NT") {
            sc.kind = nec5::SeamCard::nt;
        } else if (lc.card->kind == "TL") {
            sc.kind = nec5::SeamCard::tl;
        } else {
            decline("a network card of another kind (the reference raises)");
        }
        for (int i = 0; i < 6; i++) sc.payload[i] = lc.card->payload[i];
        if (sc.kind == nec5::SeamCard::tl) {
            double z0, length;
            bool crossed;
            tl_line(deck, *lc.card, z0, length, crossed);
            sc.payload[1] = length;  // the solve reads |F1| and F1's sign itself
        }
        sc.site_a = lc.port_a;
        sc.site_b = lc.port_b;
        out.push_back(sc);
    }
    return out;
}

// `DeckSolver.network_connection_points(group_index)`: (tag, segment, port)
// per live connection point, the unsourced ones first, each in discovery order
std::vector<std::pair<ll, std::pair<ll, ll>>> network_connection_points(const Ctx &c, const std::vector<LiveCard> &live,
                                                                        const std::vector<ll> &sourced) {
    const PortalDeck &deck = c.ss->deck;
    std::vector<std::pair<ll, ll>> seen;  // (segment, port)
    for (const LiveCard &lc : live) {
        const std::pair<ll, ll> ends[2] = {
            {global_segment(deck.structure.wires, lc.card->address_a[0], lc.card->address_a[1]), lc.port_a},
            {global_segment(deck.structure.wires, lc.card->address_b[0], lc.card->address_b[1]), lc.port_b}};
        for (const auto &e : ends)
            if (std::find(seen.begin(), seen.end(), e) == seen.end()) seen.push_back(e);
    }
    std::vector<std::pair<ll, std::pair<ll, ll>>> out;
    for (int pass = 0; pass < 2; pass++)
        for (const auto &e : seen) {
            const bool is_sourced = std::find(sourced.begin(), sourced.end(), e.first) != sourced.end();
            if (is_sourced != (pass == 1)) continue;
            const SegmentRow &seg = c.sb->tables.segments.at(static_cast<std::size_t>(e.first - 1));
            out.push_back({i64(seg.tag), {e.first, e.second}});
        }
    return out;
}

// `_portal._advise_point_gaps(solver, result, aip_rows, freq_mhz)`: each
// driven segment, a gap of zero width at its centre, on its own printed V/I
// (`ground_z` is 0.0 in these dialects).
void advise_point_gaps(Ctx &c, const RunResult &r, double freq) {
    if (!point_gap::armed()) return;
    if (r.networked) point_gap::forget();
    const point_gap::Under under = r.pec      ? point_gap::Under::pec
                                   : r.finite ? point_gap::Under::medium
                                              : point_gap::Under::none;
    const double omega_f = 2.0 * kPi * freq * 1e6;
    const cd medium(r.eps_r, -r.sigma / (omega_f * point_gap::EPS0));
    std::vector<point_gap::Gap> gaps;
    for (const auto &d : r.driven) {
        const SegmentRow &seg = c.sb->tables.segments.at(static_cast<std::size_t>(d.second.first - 1));
        const cd current = r.i_source[static_cast<std::size_t>(d.first)];
        point_gap::Gap gap;
        gap.label = "the source on segment " + std::to_string(d.second.first) + " (tag " + seg.tag.str() + ")";
        gap.radius = seg.radius;
        gap.impedance = current != cd(0.0, 0.0) ? cdiv(d.second.second, current) : cd(0.0, 0.0);
        point_gap::place(gap, seg.centre[2], norm3(seg.direction), under, medium);
        gaps.push_back(gap);
    }
    point_gap::advise(gaps, 2.0 * kPi * kCLight / r.wavelength, freq, c.point_gap_spoken);
}

// `DeckSolver.solve_group(group, freq, group_index)`, and the advisory
// `_run_records` reads off it
RunResult solve_group(Ctx &c, const PortalGroup &group, double freq, ll group_index) {
    const BuildTables &bt = c.sb->tables;
    const PortalDeck &deck = c.ss->deck;
    RunResult r;
    // a wire below the plane is the engine's to serve or decline
    // (momwire#1607 B6: the sinusoidal front's `_wire_media`)
    r.point = point_for(*c.sb, freq, group.ek, group.environment, c.nec2);
    r.pec = group.environment.ground.kind == Ground::pec;
    r.finite = group.environment.ground.kind == Ground::finite;
    r.eps_r = group.environment.ground.eps_r;
    r.sigma = group.environment.ground.sigma;
    // `_far_ground_card(deck)`: the deck's last GD; with the group's second
    // medium it is `_far_field_ground(gd, second)`, and over a ground the
    // cliff `_pattern` hands the row builder (`_CIRCULAR_CLIFF`)
    const nec5::Card *gd = nullptr;
    for (const nec5::Card &card : c.ss->deck.data_cards)
        if (card.mnemonic == "GD") gd = &card;
    if (gd != nullptr && group.environment.has_second_medium && !c.nec2) {
        if (!(gd->i(0) == nec5::Int(2))) decline("a GD card other than GD 2 (the slot refuses it)");
        const SecondMedium &sm = group.environment.second_medium;
        r.has_far_field_ground = true;
        r.far_field_ground.kind = "CIRCLE CLIFF";
        r.far_field_ground.edge_distance = sm.edge_distance;
        r.far_field_ground.height = sm.height;
        r.far_field_ground.eps_r2 = sm.eps_r;
        r.far_field_ground.sigma2 = sm.sigma;
        if (r.pec || r.finite) {
            r.cliff = true;
            r.far_cliff.mode = 3;
            r.far_cliff.edge_distance = sm.edge_distance;
            r.far_cliff.height = sm.height;
            r.far_cliff.eps_r2 = sm.eps_r;
            r.far_cliff.sigma2 = sm.sigma;
        }
    }
    const OperatingPoint &op = c.sb->points[r.point];
    const EngineSolve &es = c.engine->solve(r.point);
    r.fill_seconds = es.fill_seconds;
    r.factor_seconds = es.factor_seconds;
    r.wavelength = op.wavelength;
    const ll P = es.n_ports, N = es.n_basis;
    if (static_cast<ll>(op.signs.size()) != P) decline("a port-space mismatch (the reference raises)");
    const double omega = 2.0 * kPi * freq * 1e6;
    // Y in the deck's signs: y * signs[:, None] * signs[None, :]
    nec5::CMat y(P, P);
    for (ll i = 0; i < P; i++)
        for (ll j = 0; j < P; j++)
            y.at(i, j) = cm(cm(es.y[static_cast<std::size_t>(i * P + j)], cd(op.signs[static_cast<std::size_t>(i)], 0.0)),
                            cd(op.signs[static_cast<std::size_t>(j)], 0.0));
    // `_driven(group)`
    for (std::size_t k = 0; k < bt.ports.size() && k < bt.feed_index.size(); k++)
        for (const PortalSource &s : group.sources)
            if (s.tag == bt.ports[k].first && s.seg == bt.ports[k].second)
                r.driven.push_back({bt.feed_index[k],
                                    {global_segment(deck.structure.wires, s.tag, s.seg), s.volts}});
    auto is_current = [&](ll port) {
        return std::find(bt.current_ports.begin(), bt.current_ports.end(), port) != bt.current_ports.end();
    };
    bool has_set = false;
    cd set_current;
    if (r.driven.size() == 1 && is_current(r.driven[0].first)) {
        has_set = true;
        set_current = r.driven[0].second.second;
        r.driven[0].second.second = cd(1.0, 0.0);
    }
    std::vector<cd> v_source(static_cast<std::size_t>(P), cd(0.0, 0.0));
    for (const auto &d : r.driven) v_source.at(static_cast<std::size_t>(d.first)) = d.second.second;
    const std::vector<cd> z_load = load_impedances(bt, P, omega, group_index);
    bool phased = false;
    if (r.driven.size() > 1)
        for (const auto &d : r.driven) phased = phased || is_current(d.first);
    nec5::CMat system(P, P);
    for (ll i = 0; i < P; i++)
        for (ll j = 0; j < P; j++)
            system.at(i, j) = cadd(cd(i == j ? 1.0 : 0.0, 0.0), cm(z_load[static_cast<std::size_t>(i)], y.at(i, j)));
    // the network cards in force at this group (`build_reducer` is None
    // without one)
    const std::vector<LiveCard> live = live_cards(deck, op.ports, group_index);
    const std::vector<nec5::SeamCard> cards = seam_cards(deck, live);
    r.networked = !live.empty();
    std::vector<ll> driven_ports;
    for (const auto &d : r.driven) driven_ports.push_back(d.first);
    // `respond(v_source)`: (v_gap, v_applied, i_port, i_source); with a
    // network `_composed` and `v_gap = v_applied - z_load * i_port`
    auto respond = [&](const std::vector<cd> &v, const std::vector<ll> &held, std::vector<cd> &v_gap,
                       std::vector<cd> &v_applied, std::vector<cd> &i_port, std::vector<cd> &i_source) {
        if (!r.networked) {
            v_gap = np_solve(*c.np, system, v);
            i_port.assign(static_cast<std::size_t>(P), cd(0.0, 0.0));
            if (P > 0) {
                const nec5::Op vo{v_gap.data(), P, 1, 1, 0};
                rp::np_matmul(*c.np, y.op(), vo, i_port.data(), 1, 0);
            }
            // the gap's voltage plus the drop across a load on the driven
            // segment, `v_gap + z_load * i_port` (momwire#1813)
            v_applied.assign(static_cast<std::size_t>(P), cd(0.0, 0.0));
            for (ll k = 0; k < P; k++) {
                const std::size_t q = static_cast<std::size_t>(k);
                v_applied[q] = cadd(v_gap[q], cm(z_load[q], i_port[q]));
            }
            i_source = i_port;
            return;
        }
        std::vector<int64_t> h(held.begin(), held.end()), dv(driven_ports.begin(), driven_ports.end());
        // `nec_line_wavelength(wavelength)` (momwire#2239): NEC phases its
        // lines at 299.8/f, not at the SI wavelength the antenna solves at
        const double line_wavelength = op.wavelength * kLineWavelengthScale;
        const rp::NetState ns = rp::composed(cards, y, z_load, v, h, dv, line_wavelength, *c.np);
        v_applied = ns.v_applied;
        i_port = ns.i_port;
        i_source = ns.i_source;
        v_gap.assign(static_cast<std::size_t>(P), cd(0.0, 0.0));
        for (ll k = 0; k < P; k++) {
            const std::size_t q = static_cast<std::size_t>(k);
            v_gap[q] = rp::c_sub(v_applied[q], cm(z_load[q], i_port[q]));
        }
    };
    if (!phased) {
        respond(v_source, {}, r.v_gap, r.v_applied, r.i_port, r.i_source);
    } else {
        // `_phased_drive` with no network: the driven ports partition into
        // the set currents (I) and the set voltages (V); M, the driven
        // ports' voltage-to-current map, is measured a unit probe at a time,
        // M[I, I] V_I = I_spec - M[I, V] V_V is solved, and one last
        // response at the full voltages is the state
        const std::size_t D = r.driven.size();
        std::vector<ll> ports;
        for (const auto &d : r.driven) ports.push_back(d.first);
        for (std::size_t a = 0; a < D; a++)
            for (std::size_t b = a + 1; b < D; b++)
                if (ports[a] == ports[b]) decline("two sources of one execute group on one segment (the reference refuses)");
        std::vector<cd> spec;
        for (const auto &d : r.driven) spec.push_back(d.second.second);
        std::vector<std::size_t> i_rows, v_rows;
        for (std::size_t k = 0; k < D; k++) (is_current(ports[k]) ? i_rows : v_rows).push_back(k);
        nec5::CMat m(static_cast<ll>(D), static_cast<ll>(D));
        std::vector<cd> g, va, ip, is;
        for (std::size_t col = 0; col < D; col++) {
            std::vector<cd> probe(static_cast<std::size_t>(P), cd(0.0, 0.0));
            probe[static_cast<std::size_t>(ports[col])] = cd(1.0, 0.0);
            respond(probe, ports, g, va, ip, is);
            for (std::size_t k = 0; k < D; k++)
                m.at(static_cast<ll>(k), static_cast<ll>(col)) = is[static_cast<std::size_t>(ports[k])];
        }
        const ll ni = static_cast<ll>(i_rows.size()), nv = static_cast<ll>(v_rows.size());
        std::vector<cd> rhs;
        for (std::size_t k : i_rows) rhs.push_back(spec[k]);
        if (nv > 0) {
            nec5::CMat miv(ni, nv);
            std::vector<cd> sv(static_cast<std::size_t>(nv));
            for (ll a = 0; a < ni; a++)
                for (ll b = 0; b < nv; b++)
                    miv.at(a, b) = m.at(static_cast<ll>(i_rows[static_cast<std::size_t>(a)]),
                                        static_cast<ll>(v_rows[static_cast<std::size_t>(b)]));
            for (ll b = 0; b < nv; b++) sv[static_cast<std::size_t>(b)] = spec[v_rows[static_cast<std::size_t>(b)]];
            std::vector<cd> prod(static_cast<std::size_t>(ni), cd(0.0, 0.0));
            const nec5::Op so{sv.data(), nv, 1, 1, 0};
            rp::np_matmul(*c.np, miv.op(), so, prod.data(), 1, 0);
            for (ll a = 0; a < ni; a++)
                rhs[static_cast<std::size_t>(a)] = rp::c_sub(rhs[static_cast<std::size_t>(a)], prod[static_cast<std::size_t>(a)]);
        }
        nec5::CMat mii(ni, ni);
        for (ll a = 0; a < ni; a++)
            for (ll b = 0; b < ni; b++)
                mii.at(a, b) = m.at(static_cast<ll>(i_rows[static_cast<std::size_t>(a)]),
                                    static_cast<ll>(i_rows[static_cast<std::size_t>(b)]));
        const std::vector<cd> vi = np_solve(*c.np, mii, rhs);
        std::vector<cd> volts = spec;
        for (ll a = 0; a < ni; a++) volts[i_rows[static_cast<std::size_t>(a)]] = vi[static_cast<std::size_t>(a)];
        std::vector<cd> vs(static_cast<std::size_t>(P), cd(0.0, 0.0));
        for (std::size_t k = 0; k < D; k++) vs[static_cast<std::size_t>(ports[k])] = volts[k];
        respond(vs, ports, r.v_gap, r.v_applied, r.i_port, r.i_source);
        for (std::size_t k : i_rows) {
            r.i_source[static_cast<std::size_t>(ports[k])] = spec[k];
            if (!r.networked) r.i_port[static_cast<std::size_t>(ports[k])] = spec[k];
        }
        for (std::size_t k : i_rows) r.driven[k].second.second = r.v_applied[static_cast<std::size_t>(ports[k])];
    }
    if (has_set) {
        const ll port = r.driven[0].first;
        const cd is = r.i_source[static_cast<std::size_t>(port)];
        if (is == cd(0.0, 0.0)) decline("a current source on a port that takes no current (the reference refuses)");
        const cd scale = cdiv(set_current, is);
        for (auto *v : {&r.v_gap, &r.v_applied, &r.i_port, &r.i_source})
            for (cd &x : *v) x = cm(x, scale);
        r.i_source[static_cast<std::size_t>(port)] = set_current;
        r.driven[0].second.second = r.v_applied[static_cast<std::size_t>(port)];
    }
    // coeffs = X @ (signs * v_gap)
    std::vector<cd> sv(static_cast<std::size_t>(P));
    for (ll j = 0; j < P; j++)
        sv[static_cast<std::size_t>(j)] = cm(cd(op.signs[static_cast<std::size_t>(j)], 0.0), r.v_gap[static_cast<std::size_t>(j)]);
    r.coeffs.assign(static_cast<std::size_t>(N), cd(0.0, 0.0));
    if (N > 0) {
        const nec5::Op xo{es.x.data(), N, P, es.x_s0, es.x_s1};
        const nec5::Op vo{sv.data(), P, 1, 1, 0};
        rp::np_matmul(*c.np, xo, vo, r.coeffs.data(), 1, 0);
    }
    r.segment_currents = segment_currents(c, r.point, r.coeffs);
    r.segment_charges = segment_charges(c, r.point, r.coeffs, (2.0 * kPi * kCLight) / op.wavelength);
    // the power budget
    double total = 0.0;
    for (const auto &d : r.driven) {
        const cd i = r.i_source[static_cast<std::size_t>(d.first)];
        total = total + scmul(d.second.second, std::conj(i)).real();
    }
    r.p_in = 0.5 * total;
    std::vector<double> terms;
    for (ll p = 0; p < P; p++) {
        const cd i = r.i_port[static_cast<std::size_t>(p)];
        const double a = std::hypot(i.real(), i.imag());
        terms.push_back(z_load[static_cast<std::size_t>(p)].real() * (a * a));
    }
    const double p_load = 0.5 * rp::np_pairwise(terms.data(), static_cast<int64_t>(terms.size()));
    // `p_wire`: the wires' own loss, read when a wire carries a material
    // (`DeckSolver._lossy`)
    const double p_wire = bt.lossy ? c.engine->wire_loss_power(r.point, r.coeffs) : 0.0;
    r.p_structure = (p_load + p_wire) + 0.0;
    if (!r.networked) {
        r.p_radiated = r.p_in - r.p_structure;
    } else {
        // what crossed the gaps, 1/2 Re(V_gap I*), is radiation plus wire
        // loss; what the source delivered but the gaps did not receive went
        // into the network
        if (P >= 16384) decline("a network deck with a port count past numpy's temporary elision");
        std::vector<double> gap(static_cast<std::size_t>(P));
        for (ll p = 0; p < P; p++) {
            const std::size_t q = static_cast<std::size_t>(p);
            gap[q] = cm(r.v_gap[q], std::conj(r.i_port[q])).real();
        }
        const double p_gap = 0.5 * rp::np_pairwise(gap.data(), static_cast<int64_t>(gap.size()));
        r.p_radiated = (p_gap - p_wire) - 0.0;
        r.p_network = (r.p_in - p_load) - p_gap;
        if (std::fabs(r.p_network) <= 1e-9 * std::fabs(r.p_in)) r.p_network = 0.0;  // _NETWORK_LOSS_FLOOR
        std::vector<ll> sourced;
        for (const auto &d : r.driven) sourced.push_back(d.second.first);
        r.network_points = network_connection_points(c, live, sourced);
    }
    r.efficiency = r.p_in > 0 ? (100.0 * r.p_radiated) / r.p_in : 0.0;
    advise_point_gaps(c, r, freq);
    return r;
}

// `_medium(ground, freq)`'s eps_c: `complex(eps_r, -sigma / (omega * 8.854e-12))`,
// omega = 2 pi f
cd medium_eps_c(const RunResult &r, double freq) {
    const double omega = 2.0 * kPi * freq * 1e6;
    return cd(r.eps_r, (-r.sigma) / (omega * 8.854e-12));
}

// `_local_wavelength(wavelength, medium, ground_z)`: below a finite ground's
// interface a row is normalised by the medium's wavelength
double local_wavelength(const RunResult &r, double freq, double wavelength, double z) {
    if (!r.finite || !(z < 0.0)) return wavelength;
    const cd root = std::sqrt(medium_eps_c(r, freq));
    return wavelength / std::hypot(root.real(), root.imag());
}

// `_charges` + `_charge_rows`
std::vector<ValueRow> charge_rows(Ctx &c, const RunResult &r, double freq, double local) {
    const std::vector<GeometryWire> &wires = c.ss->deck.structure.wires;
    const OperatingPoint &op = c.sb->points[r.point];
    const Walk &w = c.walk(r.point);
    const double omega = 2.0 * kPi * freq * 1e6;
    struct PEnd {
        Point3 start, end;
        double length;
    };
    std::vector<PEnd> pends;
    const SolverArgs solved = solved_wires(op.args, c.engine->dedup(r.point));
    for (std::size_t p = 0; p < solved.wires.size(); p++) {
        const std::vector<double> arc = arc_at_knot(w.knots[p]);
        pends.push_back({solved.wires[p].front(), solved.wires[p].back(), arc.back()});
    }
    std::vector<std::vector<double>> positions(pends.size());
    std::map<std::pair<std::size_t, bool>, std::pair<std::size_t, std::size_t>> slots;
    for (std::size_t wi = 0; wi < wires.size(); wi++) {
        const ll first = c.t->wire_first[wi], last = first + wires[wi].n_seg - 1;
        for (int side = 0; side < 2; side++) {
            const bool at_start = side == 0;
            const double *point = at_start ? wires[wi].p1 : wires[wi].p2;
            const bool free = at_start ? c.t->connections[static_cast<std::size_t>(first)].first == 0
                                       : c.t->connections[static_cast<std::size_t>(last)].second == 0;
            if (!free) continue;
            const double tol = std::max(norm3(point), 1.0) * 1e-9;
            for (std::size_t p = 0; p < pends.size(); p++) {
                double ds[3], de[3];
                for (int k = 0; k < 3; k++) {
                    ds[k] = pends[p].start[static_cast<std::size_t>(k)] - point[k];
                    de[k] = pends[p].end[static_cast<std::size_t>(k)] - point[k];
                }
                double s;
                if (norm3(ds) <= tol)
                    s = 0.0;
                else if (norm3(de) <= tol)
                    s = pends[p].length;
                else
                    continue;
                slots[{wi, at_start}] = {p, positions[p].size()};
                positions[p].push_back(s);
                break;
            }
        }
    }
    std::map<std::pair<std::size_t, bool>, cd> end_charges;
    if (!slots.empty()) {
        const std::vector<std::vector<cd>> slopes = c.engine->current_slopes(r.point, r.coeffs, positions);
        const cd jw = py_mul(cd(0.0, 1.0), cd(omega, 0.0));
        for (const auto &kv : slots) {
            const cd v = slopes.at(kv.second.first).at(kv.second.second);
            end_charges[kv.first] = cdiv(cd(-v.real(), -v.imag()), jw);
        }
    }
    std::vector<ValueRow> rows;
    const std::vector<SegmentRow> &segs = c.sb->tables.segments;
    for (std::size_t wi = 0; wi < wires.size(); wi++) {
        const ll first = c.t->wire_first[wi];
        const SegmentRow &s0 = segs[static_cast<std::size_t>(first)];
        const SegmentRow &sl = segs[static_cast<std::size_t>(first + wires[wi].n_seg - 1)];
        const double length = norm3(s0.direction);
        auto end_row = [&](const SegmentRow &seg, const double *point, cd q) {
            const double lw = local_wavelength(r, freq, local, point[2]);
            double ce[3];
            for (int k = 0; k < 3; k++) ce[k] = point[k] / lw;
            rows.push_back(value_row(seg.number, i64(seg.tag), ce, length / lw, q, true));
        };
        auto it = end_charges.find({wi, true});
        if (it != end_charges.end()) end_row(s0, wires[wi].p1, it->second);
        for (ll k = 0; k < wires[wi].n_seg; k++) {
            const SegmentRow &seg = segs[static_cast<std::size_t>(first + k)];
            const double lw = local_wavelength(r, freq, local, seg.centre[2]);
            double ce[3];
            for (int m = 0; m < 3; m++) ce[m] = seg.centre[static_cast<std::size_t>(m)] / lw;
            rows.push_back(value_row(seg.number, i64(seg.tag), ce, length / lw,
                                     r.segment_charges[static_cast<std::size_t>(seg.number - 1)]));
        }
        it = end_charges.find({wi, false});
        if (it != end_charges.end()) end_row(sl, wires[wi].p2, it->second);
    }
    return rows;
}

// The run's current at subdivided arcs, asked of the basis
// (`currents_at_knots(coeffs, s_array)`)
class EngineSampler : public nec5::CurrentSampler {
  public:
    EngineSampler(RunEngine &e, std::size_t point, const std::vector<cd> &coeffs)
        : e_(&e), point_(point), coeffs_(coeffs) {}
    std::vector<cd> at(std::size_t, const nec5::WireWalk &ww, const std::vector<double> &arcs) const override {
        return e_->currents_at_arcs(point_, coeffs_, static_cast<std::size_t>(ww.solved), arcs);
    }
    std::vector<int64_t> halved(std::size_t, const nec5::WireWalk &ww) const override {
        return e_->far_halved(point_, static_cast<std::size_t>(ww.solved));
    }

  private:
    RunEngine *e_;
    std::size_t point_;
    const std::vector<cd> &coeffs_;
};

// `solver.far_elements(coeffs)` (momwire#1664) for a basis that integrates:
// the Gauss sources over the caller's wires (a dropped copy at zero current),
// sampled by the basis at their arcs.
void far_gauss_of(Ctx &c, std::size_t point, const std::vector<cd> &coeffs, std::vector<double> &mid,
                  std::vector<cd> &moment, std::vector<double> *seg_mid = nullptr) {
    std::vector<std::vector<Point3>> polys;
    std::vector<std::vector<ll>> npes;
    std::vector<ll> solved;
    input_walk(c.sb->points[point].args, c.engine->dedup(point), polys, npes, solved);
    std::vector<nec5::WireWalk> walk;
    for (std::size_t p = 0; p < polys.size(); p++) {
        nec5::WireWalk ww;
        for (const Point3 &v : polys[p]) ww.polyline.insert(ww.polyline.end(), v.begin(), v.end());
        for (ll n : npes[p]) ww.npe.push_back(n);
        ww.solved = static_cast<int64_t>(solved[p]);  // -1: a dropped copy, no current
        walk.push_back(ww);
    }
    const EngineSampler sampler(*c.engine, point, coeffs);
    mid.clear();
    moment.clear();
    if (seg_mid != nullptr) seg_mid->clear();
    rp::far_gauss_elements(walk, sampler, mid, moment, seg_mid);
}

// `_pattern(card, result, freq, gd, medium)` in free space
// `solver.element_currents(coeffs)[:2]` (subdiv 1: the knot currents), in
// the caller's wires: a dropped copy over its twin's knots, at zero current
// (momwire#1042). The far field of a basis whose current is linear between
// knots (`far_elements` for one that does not integrate).
void far_trapezoid_of(Ctx &c, std::size_t point, const std::vector<cd> &coeffs, std::vector<double> &mid,
                      std::vector<cd> &moment) {
    const std::vector<std::vector<cd>> solved_cur = c.engine->currents_at_knots(point, coeffs);
    const WireDedup *dd = c.engine->dedup(point);
    std::vector<std::vector<Point3>> polys;
    std::vector<std::vector<ll>> npes;
    std::vector<ll> solved;
    input_walk(c.sb->points[point].args, dd, polys, npes, solved);
    std::vector<std::vector<cd>> cur;
    std::vector<std::vector<double>> knots;
    for (std::size_t p = 0; p < polys.size(); p++) {
        knots.push_back(knots_of(polys[p], npes[p]));
        cur.push_back(solved[p] >= 0 ? solved_cur.at(static_cast<std::size_t>(solved[p])) : std::vector<cd>());
    }
    if (dd != nullptr)
        for (const WireDedup::Dropped &d : dd->removed) {
            // zeros sized like the twin's own knot currents
            const std::size_t t = static_cast<std::size_t>(solved.at(static_cast<std::size_t>(d.twin)));
            cur.at(static_cast<std::size_t>(d.copy)).assign(solved_cur.at(t).size(), cd(0.0, 0.0));
        }
    mid.clear();
    moment.clear();
    for (std::size_t p = 0; p < cur.size(); p++) {
        const std::vector<double> &k = knots[p];
        if (cur[p].size() != k.size() / 3) decline("an engine's knots that do not match the walk");
        for (std::size_t q = 0; q + 1 < cur[p].size(); q++) {
            const cd element = cm(cd(0.5, 0.0), cadd(cur[p][q + 1], cur[p][q]));
            for (int m = 0; m < 3; m++) {
                mid.push_back(0.5 * (k[3 * (q + 1) + m] + k[3 * q + m]));
                moment.push_back(cm(element, cd(k[3 * (q + 1) + m] - k[3 * q + m], 0.0)));
            }
        }
    }
}

PrintPatternBlock pattern(Ctx &c, const nec5::Card &card, const RunResult &r, double freq) {
    // `solver.far_elements(coeffs, segment_mids=True)`: a basis that
    // integrates (momwire#1664) gives its Gauss sources and their segments'
    // midpoints (a cliff picks its medium per segment); any other, the
    // trapezoid moments of `element_currents(coeffs)`. Decided first, so the
    // trapezoid is never built to be thrown away.
    std::vector<double> mid, seg_mid;
    std::vector<cd> moment;
    if (c.engine->far_integrates(r.point))
        far_gauss_of(c, r.point, r.coeffs, mid, moment, &seg_mid);
    else
        far_trapezoid_of(c, r.point, r.coeffs, mid, moment);
    rp::FarCliff cliff = r.far_cliff;
    if (!seg_mid.empty()) cliff.seg_mid = &seg_mid;
    nec5::Request rq;
    rq.kind = nec5::Request::far_field;
    const nec5::Int one(1);
    rq.n_theta = card.i(1) < one ? one : card.i(1);
    rq.n_phi = card.i(2) < one ? one : card.i(2);
    rq.xnda = card.i(3);
    rq.theta0_deg = card.f(4);
    rq.phi0_deg = card.f(5);
    rq.d_theta_deg = card.f(6);
    rq.d_phi_deg = card.f(7);
    rq.mode = nec5::Int(0);
    // RP's tenth field, GNOR (`_pattern`'s `gnor_db=card.f(9)`)
    rq.gnor_db = card.f(9);
    rp::PatternBlock b;
    try {
        b = rp::far_pattern(rq, mid, moment, r.pec ? 1 : r.finite ? 2 : 0, r.eps_r, r.sigma, freq, r.wavelength,
                            r.p_in, r.p_radiated, r.cliff ? &cliff : nullptr);
    } catch (const nec5::PrintoutDecline &e) {
        decline(e.reason);
    }
    PrintPatternBlock out;
    for (const rp::PatternRow &x : b.rows) {
        PrintPatternRow row;
        row.theta_deg = x.theta;
        row.phi_deg = x.phi;
        row.vert_db = x.vert;
        row.hor_db = x.hor;
        row.total_db = x.total;
        row.axial_ratio = x.axial;
        row.tilt_deg = x.tilt;
        row.sense = x.sense;
        row.e_theta_magnitude = x.et_mag;
        row.e_theta_phase_deg = x.et_deg;
        row.e_phi_magnitude = x.ep_mag;
        row.e_phi_phase_deg = x.ep_deg;
        out.rows.push_back(row);
    }
    out.has_average = b.has_average;
    out.average_power_gain = b.average_power_gain;
    out.solid_angle_pi = b.solid_angle_pi;
    out.power_radiated_4pi = b.power_radiated_4pi;
    out.directive = b.directive;
    // XNDA's N digit: the NORMALIZED GAIN table, which a range leaves as it is
    out.normalized_kind = b.normalized_kind;
    out.normalization_db = b.normalization_db;
    out.normalized = b.normalized;
    const double range_m = card.f(8);
    if (range_m == 0.0) return out;
    // `_at_range(block, range_m, freq, medium, grounded)`
    const double k = (2.0 * kPi * freq) / kCMhzM;
    const double rad = -k * range_m;
    const double shift = py_degrees(py_atan2(std::sin(rad), std::cos(rad)));
    // a row below the horizon over a ground keeps the LOWER medium's phase:
    // 0.0 over a perfect ground (p32); over a Sommerfeld ground the phase of
    // exp(-jkR) at k * sqrt(eps_c), with its magnitude line (p31)
    double below_shift = 0.0;
    if (r.finite) {
        const cd eps_c = medium_eps_c(r, freq);
        const cd root = std::sqrt(eps_c);  // np.sqrt: glibc's csqrt
        const cd k_lower = scmul(cd(k, 0.0), root);  // float * np.complex128: numpy's scalar product
        const double x = -k_lower.real() * range_m;
        below_shift = py_degrees(py_atan2(std::sin(x), std::cos(x)));
        out.has_lower = true;
        out.lower_range_mag = std::exp(k_lower.imag() * range_m) / range_m;
        out.lower_range_phase_deg = below_shift;
    }
    const bool grounded = r.pec || r.finite;
    for (PrintPatternRow &row : out.rows) {
        const bool below = grounded && row.theta_deg > 90.0 + 1e-9;
        row.e_theta_magnitude = row.e_theta_magnitude / range_m;
        row.e_phi_magnitude = row.e_phi_magnitude / range_m;
        row.e_theta_phase_deg = below ? below_shift : row.e_theta_phase_deg + shift;
        row.e_phi_phase_deg = below ? below_shift : row.e_phi_phase_deg + shift;
    }
    out.has_range = true;
    out.range_m = range_m;
    out.range_phase_deg = shift;
    return out;
}

// `_near_field(card, result, deck_solver)`: one NE / NH table over free
// space, a perfect ground or the Sommerfeld one, by the NEC-5 seam's readout
// (`near_field_at` over `element_currents(coeffs, subdiv=8)`)
PrintNearBlock near_field(Ctx &c, const nec5::Card &card, const RunResult &r) {
    nec5::Request rq;
    rq.kind = nec5::Request::near_field;
    rq.magnetic = card.mnemonic == "NH";
    rq.coordinates = card.i(0);
    for (int i = 0; i < 3; i++) {
        const nec5::Int n = card.i(1 + i);
        rq.counts[i] = n < nec5::Int(1) ? nec5::Int(1) : n;  // max(card.i(k), 1)
        rq.origin[i] = card.f(4 + i);
        rq.step[i] = card.f(7 + i);
    }
    const std::vector<double> points = rp::near_grid(rq);
    const std::vector<GeometryWire> &wires = c.ss->deck.structure.wires;
    if (wires.empty()) decline("a near field with no wire");
    // `_refuse_finite_ground_near_field` over a finite ground. Both doors
    // (the NEC-4.2 slot and the nec2 portal) read a deck with a buried wire,
    // and a point in the soil, through the buried composition
    // (`_near_buried`, momwire#1659), which this run half does not carry:
    // both decline, so the launcher answers them. What is left is
    // `near_point_refusal(..., below=False)`'s one cell, a point on a wire
    // end standing on the ground (the solver's own per-wire tolerance),
    // refused in Python's sentence.
    if (r.finite) {
        const std::string &mn = card.mnemonic;
        for (const GeometryWire &w : wires) {
            const double tol = nec5::ground_touch_tol(w.p1, w.p2);
            if (std::min(w.p1[2], w.p2[2]) < 0.0 - tol)
                decline("a near field of a deck with a buried wire (the buried composition)");
        }
        for (std::size_t q = 0; q < points.size() / 3; q++)
            if (points[3 * q + 2] < 0.0) decline("a near-field point in the soil (the buried composition)");
        const auto where = [&](std::size_t q) {
            return "(" + nec5::format_g(points[3 * q]) + ", " + nec5::format_g(points[3 * q + 1]) + ", " +
                   nec5::format_g(points[3 * q + 2]) + ") metres";
        };
        struct Contact {
            std::size_t wire;
            const double *end;
            double tol;
        };
        std::vector<Contact> contacts;
        for (std::size_t i = 0; i < wires.size(); i++) {
            const GeometryWire &w = wires[i];
            const double tol = nec5::ground_touch_tol(w.p1, w.p2);
            for (const double *end : {w.p1, w.p2})
                if (std::fabs(end[2] - 0.0) <= tol) contacts.push_back(Contact{i, end, tol});
        }
        for (std::size_t q = 0; q < points.size() / 3; q++)
            for (const Contact &ct : contacts) {
                const double d[3] = {points[3 * q] - ct.end[0], points[3 * q + 1] - ct.end[1],
                                     points[3 * q + 2] - ct.end[2]};
                if (norm3(d) <= ct.tol)
                    throw Refusal(mn + " asks for the field at " + where(q) + ", which is where wire " +
                                  wires[ct.wire].tag.str() +
                                  " stands on the finite ground, and the field AT a wire's ground contact "
                                  "over a finite ground is singular (the image cancels the contact charge "
                                  "only by 2/(1+epsilon)), so no sampling of it converges. Every point off "
                                  "the contact is served");
            }
    }
    double radius = wires[0].radius;  // `min(w.radius for w in self.wires)`
    for (const GeometryWire &w : wires)
        if (w.radius < radius) radius = w.radius;
    const SolverArgs &args = c.sb->points[r.point].args;
    std::vector<std::vector<Point3>> polys;
    std::vector<std::vector<ll>> npes;
    std::vector<ll> solved;
    input_walk(args, c.engine->dedup(r.point), polys, npes, solved);
    std::vector<nec5::WireWalk> walk;
    for (std::size_t p = 0; p < polys.size(); p++) {
        nec5::WireWalk ww;
        for (const Point3 &v : polys[p]) ww.polyline.insert(ww.polyline.end(), v.begin(), v.end());
        for (ll n : npes[p]) ww.npe.push_back(n);
        ww.solved = static_cast<int64_t>(solved[p]);  // -1: a dropped copy, no current
        walk.push_back(ww);
    }
    const EngineSampler sampler(*c.engine, r.point, r.coeffs);
    const nec5::ElementCurrents el = rp::element_currents_sub(walk, sampler, 8);
    const double k = 2.0 * kPi / r.wavelength;
    const int ground = r.finite ? 2 : r.pec ? 1 : 0;
    const double omega = c.engine->solver_omega(r.point);
    const nec5::replay::NearBlock b = rp::near_field(rq, points, el, k, radius, ground, args.ground.eps_r,
                                                     args.ground.sigma, omega, c.engine->solver_eps0(r.point));
    PrintNearBlock out;
    out.magnetic = b.magnetic;
    for (const nec5::replay::NearRow &row : b.rows) {
        PrintNearRow pr;
        for (int i = 0; i < 3; i++) {
            pr.point[i] = row.point[i];
            pr.magnitudes[i] = row.mag[i];
            pr.phases_deg[i] = row.deg[i];
        }
        out.rows.push_back(pr);
    }
    return out;
}

// `_tables(card, ...)`: (patterns, near fields)
void tables(Ctx &c, bool has_card, const nec5::Card &card, const RunResult &r, double freq,
            std::vector<PrintPatternBlock> &patterns, std::vector<PrintNearBlock> &near_fields) {
    if (!has_card) return;
    if (card.mnemonic == "RP") {
        patterns.push_back(pattern(c, card, r, freq));
        return;
    }
    near_fields.push_back(near_field(c, card, r));
}

// `_run(...)`
PrintRun run(Ctx &c, const PortalGroup &group, ll index, double freq, const RunResult &r, bool has_echo,
             ll echo_through, bool preamble) {
    const PortalDeck &deck = c.ss->deck;
    const double wavelength = kCMhzM / freq;
    const double local = wavelength;
    PrintRun out;
    out.report = false;
    out.has_echo_through = has_echo;
    out.echo_through = echo_through;
    tables(c, group.has_report, group.report, r, freq, out.patterns, out.near_fields);
    out.has_far_field_ground = r.has_far_field_ground;
    out.far_field_ground = r.far_field_ground;
    if (group.has_pq && i64(group.pq.flag) != -1) {
        out.has_charges = true;
        out.charges = charge_rows(c, r, freq, local);
    }
    std::map<ll, ll> gap_current;  // segment -> port
    for (const auto &d : r.driven) gap_current[d.second.first] = d.first;
    for (const auto &np_ : r.network_points) gap_current[np_.second.first] = np_.second.second;
    // `_run`: PT -1 in force prints no CURRENTS AND LOCATION section; the
    // seam serves no other PT form (momwire#1650).
    out.has_currents = !(group.has_pt && i64(group.pt.flag) == -1);
    for (const SegmentRow &seg : c.sb->tables.segments) {
        if (!out.has_currents) break;
        auto it = gap_current.find(seg.number);
        const cd value = it != gap_current.end() ? r.i_port[static_cast<std::size_t>(it->second)]
                                                 : r.segment_currents[static_cast<std::size_t>(seg.number - 1)];
        const double lw = local_wavelength(r, freq, local, seg.centre[2]);
        double ce[3];
        for (int m = 0; m < 3; m++) ce[m] = seg.centre[static_cast<std::size_t>(m)] / lw;
        out.currents.push_back(value_row(seg.number, i64(seg.tag), ce, norm3(seg.direction) / lw, value));
    }
    if (preamble) {
        out.has_preamble = true;
        PrintPreamble &p = out.preamble;
        p.frequency_mhz = freq;
        p.wavelength_m = wavelength;
        p.environment = r.pec ? "PERFECT GROUND" : "FREE SPACE";
        p.has_ground = false;
        if (r.finite) {
            // `_environment_label`: the GN type the deck wrote; `_medium`;
            // `_ground_file`: the last GN card's trailer
            const nec5::Card *gn = nullptr;
            for (const nec5::Card &card : deck.data_cards)
                if (card.mnemonic == "GN") gn = &card;
            if (gn == nullptr) decline("a Sommerfeld ground with no GN card");
            p.environment = "FINITE GROUND.  SOMMERFELD SOLUTION GN" + gn->i(0).str();
            p.has_ground = true;
            p.eps_r = r.eps_r;
            p.sigma = r.sigma;
            p.eps_c = medium_eps_c(r, freq);
            if (gn->has_trailer) {
                p.has_ground_file = true;
                p.ground_file = nec5::latin1_to_utf8(gn->trailer);
            }
        }
        for (const nec5::Card &ld : group.loads) p.loads.push_back(load_row(ld));
        p.loaded_twice = loaded_twice(c.sb->tables, index, group.loads);
        p.fill_seconds = static_cast<double>(static_cast<ll>(std::nearbyint(r.fill_seconds * 1000.0))) / 1000.0;
        p.factor_seconds =
            static_cast<double>(static_cast<ll>(std::nearbyint(r.factor_seconds * 1000.0))) / 1000.0;
    }
    // `_run_records`' source rows
    for (const auto &d : r.driven) {
        const cd volts = d.second.second;
        const cd current = r.i_source[static_cast<std::size_t>(d.first)];
        PrintPortRow row;
        row.tag = i64(c.sb->tables.segments[static_cast<std::size_t>(d.second.first - 1)].tag);
        row.segment = d.second.first;
        row.end_index = 0;
        row.voltage = volts;
        row.current = current;
        row.impedance = current != cd(0.0, 0.0) ? cdiv(volts, current) : cd(0.0, 0.0);
        row.admittance = volts != cd(0.0, 0.0) ? cdiv(current, volts) : cd(0.0, 0.0);
        row.power = 0.5 * scmul(volts, std::conj(current)).real();
        out.sources.push_back(row);
    }
    out.power.input_power = r.p_in;
    out.power.radiated_power = r.p_radiated;
    out.power.wire_loss = r.p_structure;
    out.power.efficiency_percent = r.efficiency;
    out.power.has_network_loss = false;
    // `_networks(solver, result, index)`: NETWORK DATA (with the preamble)
    // and the excitation at every connection point
    if (r.networked) {
        const std::vector<LiveCard> live = live_cards(deck, c.sb->points[r.point].ports, index);
        std::vector<ll> seen;
        for (const LiveCard &lc : live) {
            PrintNetworkRow row;
            ll ends[4];
            const nec5::Int *addr[2] = {lc.card->address_a, lc.card->address_b};
            for (int e = 0; e < 2; e++) {
                const ll segment = global_segment(deck.structure.wires, addr[e][0], addr[e][1]);
                ends[2 * e] = i64(c.sb->tables.segments.at(static_cast<std::size_t>(segment - 1)).tag);
                ends[2 * e + 1] = segment;
                if (std::find(seen.begin(), seen.end(), segment) == seen.end()) seen.push_back(segment);
            }
            row.tag_from = ends[0];
            row.segment_from = ends[1];
            row.tag_to = ends[2];
            row.segment_to = ends[3];
            const double *f = lc.card->payload;
            if (lc.card->kind == "NT") {
                row.line = false;
                row.y11 = cd(f[0], f[1]);
                row.y12 = cd(f[2], f[3]);
                row.y22 = cd(f[4], f[5]);
            } else {
                row.line = true;
                tl_line(deck, *lc.card, row.z0, row.length_m, row.crossed);
                row.shunt_a = cd(f[2], f[3]);
                row.shunt_b = cd(f[4], f[5]);
            }
            if (preamble) out.networks.push_back(row);
        }
        std::map<ll, std::pair<ll, ll>> by_segment;  // segment -> (tag, port)
        for (const auto &np_ : r.network_points) by_segment[np_.second.first] = {np_.first, np_.second.second};
        // a point a VOLTAGE source drives prints after the rest
        std::vector<ll> voltage_driven;
        for (const auto &d : r.driven)
            if (std::find(c.sb->tables.current_ports.begin(), c.sb->tables.current_ports.end(), d.first) ==
                c.sb->tables.current_ports.end())
                voltage_driven.push_back(d.second.first);
        std::vector<ll> order;
        for (int pass = 0; pass < 2; pass++)
            for (ll g : seen) {
                const bool vd = std::find(voltage_driven.begin(), voltage_driven.end(), g) != voltage_driven.end();
                if (vd == (pass == 1)) order.push_back(g);
            }
        for (ll segment : order) {
            auto it = by_segment.find(segment);
            if (it == by_segment.end()) continue;
            const ll port = it->second.second;
            const cd volts = r.v_applied[static_cast<std::size_t>(port)];
            cd current = r.i_port[static_cast<std::size_t>(port)];
            if (current.real() * current.real() + current.imag() * current.imag() <= 1.0e-20) current = cd(0.0, 0.0);
            PrintPortRow row;
            row.tag = it->second.first;
            row.segment = segment;
            row.end_index = 0;
            row.voltage = volts;
            row.current = current;
            row.impedance = current != cd(0.0, 0.0) ? py_div(volts, current) : cd(0.0, 0.0);
            row.admittance = volts != cd(0.0, 0.0) ? py_div(current, volts) : cd(0.0, 0.0);
            row.power = 0.5 * py_mul(volts, std::conj(current)).real();
            out.network_excitation.push_back(row);
        }
        if (!out.network_excitation.empty()) {
            out.power.has_network_loss = true;
            out.power.network_loss = r.p_network;
        }
    }
    return out;
}

// `solve(text, basis)` for one built structure: its `Nec4Printout`
Nec4Printout solve_structure(Ctx &c) {
    const auto t0 = std::chrono::steady_clock::now();
    const StructureSeam &ss = *c.ss;
    const PortalDeck &deck = ss.deck;
    Nec4Printout data;
    std::size_t count = 0;
    for (ll index : ss.plan) {
        const PortalGroup &group = deck.groups.at(static_cast<std::size_t>(index));
        RunResult last;
        double last_freq = 0;
        for (std::size_t step = 0; step < group.freqs_mhz.size(); step++) {
            const double freq = group.freqs_mhz[step];
            last = solve_group(c, group, freq, index);
            last_freq = freq;
            const ll echo = ss.echo_at.at(static_cast<std::size_t>(index));
            data.runs.push_back(run(c, group, index, freq, last, step == 0 && echo >= 0, echo,
                                    count == 0 || group.refilled));
        }
        for (const auto &f : ss.further)
            if (f.first == index)
                for (const auto &nc : f.second) {
                    PrintRun rep;
                    rep.report = true;
                    rep.has_echo_through = true;
                    rep.echo_through = nc.first;
                    tables(c, true, nc.second, last, last_freq, rep.patterns, rep.near_fields);
                    rep.has_far_field_ground = last.has_far_field_ground;
                    rep.far_field_ground = last.far_field_ground;
                    data.runs.push_back(rep);
                }
        count++;
    }
    data.wires = wire_rows(deck);
    data.ge_flag = 0;
    for (const nec5::Card &card : deck.geometry)
        if (card.mnemonic == "GE") {
            data.ge_flag = i64(card.i(0));
            break;
        }
    data.total_segments = static_cast<ll>(c.sb->tables.segments.size());
    symmetry_of(deck, data.cell_segments, data.symmetry_flag, data.symmetry_planes);
    if (!data.symmetry_flag) data.cell_segments = data.total_segments;
    data.junctions = c.t->junctions;
    for (std::size_t i = 0; i < c.sb->tables.segments.size(); i++) {
        const SegmentRow &seg = c.sb->tables.segments[i];
        SegmentDataRow row;
        row.number = seg.number;
        for (int m = 0; m < 3; m++) row.centre[m] = seg.centre[static_cast<std::size_t>(m)];
        const Point3 &d = seg.direction;
        row.length = norm3(d);
        row.alpha_deg = py_degrees(py_atan2(d[2], std::hypot(d[0], d[1])));
        row.beta_deg = py_degrees(py_atan2(d[1], d[0]));
        row.radius = seg.radius;
        row.i_minus = c.t->connections[i].first;
        row.i_plus = c.t->connections[i].second;
        row.tag = i64(seg.tag);
        data.segments.push_back(row);
    }
    data.run_seconds = seconds_since(t0);
    return data;
}

}  // namespace

namespace {

// One served structure's printout (`render_structure`), appended to `out`:
// true when it solved (`own`: its seconds), false when it refused (its
// refusal printout). Anything this copy does not print throws Declined.
bool one_structure(const StructureSeam &ss, const Build &b, std::size_t k, const std::string &echo,
                   bool closing, double seconds, const std::string &basis, const nec5::EngineStamp &stamp,
                   EngineFactory &engines, const nec5::NumpyLinalg &np, std::string &out, double &own) {
    own = 0.0;
    if (ss.kind == StructureSeam::refused) {
        out += render_nec4_refusal(&echo, ss.message, basis, stamp);
        return false;
    }
    if (ss.kind != StructureSeam::served)
        decline(ss.kind == StructureSeam::declined ? ss.message : "a structure the reference raises on");
    if (k >= b.structures.size()) decline("a structure the build did not reach");
    const StructureBuild &sb = b.structures[k];
    if (sb.kind == StructureBuild::refused) {
        out += render_nec4_refusal(&echo, sb.message, basis, stamp);
        return false;
    }
    if (sb.kind != StructureBuild::built)
        decline(sb.kind == StructureBuild::declined ? sb.message : "a build the reference raises on");
    const Tables t = tables_of(ss, sb);
    Ctx c;
    c.ss = &ss;
    c.sb = &sb;
    c.t = &t;
    c.engine = &engines.engine_for(sb);
    c.np = &np;
    Nec4Printout data;
    try {
        data = solve_structure(c);
    } catch (const Refusal &e) {
        // `solve`'s `except (PortalError, ValueError, ...)`: the structure's
        // refusal printout, nothing of its runs
        out += render_nec4_refusal(&echo, e.message, basis, stamp);
        return false;
    }
    own = data.run_seconds;
    data.run_seconds = own + seconds;
    out += render_nec4_printout(echo, data, basis, stamp, closing);
    return true;
}

}  // namespace

bool render(const std::string &text, const std::string &basis, const nec5::EngineStamp &stamp,
            EngineFactory &engines, const nec5::NumpyLinalg &np, std::string &out, std::string &why) {
    out.clear();
    why.clear();
    try {
        const Seam s = seam(text, basis);
        if (s.basis_refused) decline("a refused basis");
        const Build b = build(text, basis);
        double seconds = 0.0;
        for (std::size_t k = 0; k < s.structures.size(); k++) {
            const StructureSeam &ss = s.structures[k];
            double own = 0.0;
            if (!one_structure(ss, b, k, ss.echo_text, ss.closing, seconds, basis, stamp, engines, np, out, own))
                break;
            seconds += own;
        }
        return true;
    } catch (const Declined &e) {
        why = e.what();
    } catch (const nec5::PrintoutDecline &e) {
        why = e.reason;
    }
    out.clear();
    return false;
}

bool render_piece(const std::string &text, const std::string &basis, const nec5::EngineStamp &stamp,
                  EngineFactory &engines, const nec5::NumpyLinalg &np, std::string &out, std::string &why,
                  bool &go_on) {
    go_on = false;
    std::vector<nec5::Structure> all;
    bool split = false;
    try {
        split = nec5::split_structures(text, all, true);
    } catch (const nec5::ParseError &e) {
        why = "a stream piece the reference raises on";
        return false;
    }
    if (!split) return render(text, basis, stamp, engines, np, out, why);
    out.clear();
    why.clear();
    try {
        if (all.size() != 1) decline("a stream piece of more than one structure (the reference raises)");
        const std::string deck_text = all[0].deck_text(), echo = all[0].echo_text();
        const Seam s = seam(deck_text, basis);
        if (s.basis_refused) decline("a refused basis");
        if (s.structures.size() != 1) decline("a structure the seam splits again");
        const Build b = build(deck_text, basis);
        double own = 0.0;
        go_on = one_structure(s.structures[0], b, 0, echo, false, 0.0, basis, stamp, engines, np, out, own);
        return true;
    } catch (const Declined &e) {
        why = e.what();
    } catch (const nec5::PrintoutDecline &e) {
        why = e.reason;
    }
    out.clear();
    go_on = false;
    return false;
}

// --- the NEC-2 portal's run half (momwire#2065) --------------------------------

struct PortalSolve::Impl {
    const StructureSeam *ss = nullptr;
    const StructureBuild *sb = nullptr;
    Tables t;
    Ctx c;
};

PortalSolve::PortalSolve(const StructureSeam &ss, const StructureBuild &sb, RunEngine &engine,
                         const nec5::NumpyLinalg &np)
    : impl_(new Impl) {
    impl_->ss = &ss;
    impl_->sb = &sb;
    impl_->t = tables_of(ss, sb);
    impl_->c.ss = &ss;
    impl_->c.sb = &sb;
    impl_->c.t = &impl_->t;
    impl_->c.engine = &engine;
    impl_->c.np = &np;
    impl_->c.nec2 = true;
}

PortalSolve::~PortalSolve() = default;

void PortalSolve::seed() { impl_->c.engine->solve(0); }

PortalRun PortalSolve::solve_group(const PortalGroup &group, double freq, long long group_index) {
    const RunResult r = nec4::solve_group(impl_->c, group, freq, group_index);
    PortalRun out;
    out.driven = r.driven;
    out.v_gap = r.v_gap;
    out.v_applied = r.v_applied;
    out.i_port = r.i_port;
    out.i_source = r.i_source;
    out.coeffs = r.coeffs;
    out.segment_currents = r.segment_currents;
    out.segment_charges = r.segment_charges;
    out.p_in = r.p_in;
    out.p_structure = r.p_structure;
    out.p_radiated = r.p_radiated;
    out.efficiency = r.efficiency;
    out.p_network = r.p_network;
    out.fill_seconds = r.fill_seconds;
    out.factor_seconds = r.factor_seconds;
    out.wavelength = r.wavelength;
    out.networked = r.networked;
    out.network_points = r.network_points;
    out.point = r.point;
    out.pec = r.pec;
    out.finite = r.finite;
    out.eps_r = r.eps_r;
    out.sigma = r.sigma;
    out.end_cap_withdrawn = impl_->c.engine->nec2_end_cap_withdrawn(r.point);
    return out;
}

void PortalSolve::far_elements(const PortalRun &r, std::vector<double> &mid, std::vector<std::complex<double>> &moment,
                               std::vector<double> *seg_mid) {
    // `far_elements` (momwire#1664), as the slot's `pattern`: decided before
    // either is built
    Ctx &c = impl_->c;
    if (seg_mid != nullptr) seg_mid->clear();
    if (c.engine->far_integrates(r.point))
        far_gauss_of(c, r.point, r.coeffs, mid, moment, seg_mid);
    else
        far_trapezoid_of(c, r.point, r.coeffs, mid, moment);
}

PrintNearBlock PortalSolve::near_field(const nec5::Card &card, const PortalRun &r) {
    RunResult rr;
    rr.point = r.point;
    rr.coeffs = r.coeffs;
    rr.wavelength = r.wavelength;
    rr.pec = r.pec;
    rr.finite = r.finite;
    rr.eps_r = r.eps_r;
    rr.sigma = r.sigma;
    return nec4::near_field(impl_->c, card, rr);
}

bool PortalSolve::loaded_twice(long long group_index, const std::vector<nec5::Card> &cards) const {
    return nec4::loaded_twice(impl_->sb->tables, group_index, cards);
}

long long PortalSolve::global_segment(const nec5::Int &tag, const nec5::Int &seg) const {
    return nec4::global_segment(impl_->ss->deck.structure.wires, tag, seg);
}

std::vector<const NetworkCard *> PortalSolve::live_networks(long long group_index) const {
    std::vector<const NetworkCard *> out;
    const std::vector<OperatingPoint> &points = impl_->sb->points;
    if (points.empty()) return out;
    for (const LiveCard &lc : live_cards(impl_->ss->deck, points[0].ports, group_index)) out.push_back(lc.card);
    return out;
}

void PortalSolve::tl_line(const NetworkCard &card, double &z0, double &length, bool &crossed) const {
    nec4::tl_line(impl_->ss->deck, card, z0, length, crossed);
}

long long largest_solve(const std::string &text, const std::string &basis, bool open_end) {
    try {
        std::string deck = text;
        if (open_end) {
            std::vector<nec5::Structure> all;
            if (nec5::split_structures(text, all, true) && all.size() == 1) deck = all[0].deck_text();
        }
        const Build b = build(deck, basis);
        long long n = -1;
        for (const StructureBuild &sb : b.structures) {
            if (sb.kind != StructureBuild::built) break;
            for (const OperatingPoint &op : sb.points) {
                long long segs = 0;
                for (const auto &npe : op.args.n_per_edge)
                    for (long long e : npe) segs += e;
                n = std::max(n, segs);
            }
        }
        return n;
    } catch (const std::exception &) {
        return -1;
    }
}

}  // namespace nec4
}  // namespace mw
