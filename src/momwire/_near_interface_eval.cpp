// The designed near-interface tables, Python-free: see `_near_interface_eval.h`.
// Every rule below names the `_near_interface.py` function it replays.
#include "_near_interface_eval.h"
#include "_near_interface_point_core.h"
#include "_fma_inline.h"

#include "_razor_front_core.h"  // leggauss (the frozen Gauss table)
#include "_somm_grid_core.h"   // the executable's store (disk_read / disk_write)
#include "_mw_times.h"         // MOMWIRE_TIMES' ground counts
#include "_crossing_table_core.h"  // momwire#1860 L5's table (`crossing_table`)

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ni_eval {

namespace {

constexpr int SHEET_P = 12;
constexpr double SHEET_WAVES = 0.7;
constexpr double SHEET_DEAD = 18.0;
constexpr double SHEET_ROW_WORTH = 1.0 / 40.0;
constexpr double SHEET_BUILD_WEIGHT = 0.15;
constexpr double SHEET_HEIGHT_WEIGHT = 0.15;
// momwire#1956 (`crossing_sheet_retune`, opt-in): `_SHEET_RETUNE_BUILD_WEIGHT`,
// `_SHEET_RETUNE_HEIGHT_WEIGHT`
constexpr double SHEET_RETUNE_BUILD_WEIGHT = 0.01;
constexpr double SHEET_RETUNE_HEIGHT_WEIGHT = 0.01;
constexpr double SHEET_MIN_ROWS = 512;
constexpr double SHEET_MIN_DEPTH = 1e-3;
constexpr int64_t CENSUS_CHUNK = 1 << 18;
constexpr int COLUMN_P = 0;
constexpr double DETOUR = 2.0;
constexpr double LAM_MULT = 8.0;
constexpr int64_t KEY_RPOW[N_KEYS] = {1, 1, 1, 2, 2, 2};
// momwire#1860 L2 (`height_sheet_recal`): `_SHEET_HEIGHT_LONE_WORTH`,
// `_SHEET_HEIGHT_SNAP_ULPS`
constexpr double SHEET_HEIGHT_LONE_WORTH = 1.0 / 10.0;
constexpr int SHEET_HEIGHT_SNAP_ULPS = 4;

// `_sheet_weights()`: the plane and height build weights the census reads,
// the retuned pair inside a fill that asked for momwire#1956's
// `crossing_sheet_retune`. A constant either way, never the cache's state.
double sheet_build_weight() {
    return active_features().crossing_sheet_retune ? SHEET_RETUNE_BUILD_WEIGHT : SHEET_BUILD_WEIGHT;
}
double sheet_height_weight() {
    return active_features().crossing_sheet_retune ? SHEET_RETUNE_HEIGHT_WEIGHT : SHEET_HEIGHT_WEIGHT;
}

uint64_t bits(double x) {
    uint64_t u;
    std::memcpy(&u, &x, sizeof u);
    return u;
}

const std::vector<double> &gx24() {
    static const std::vector<double> x = [] {
        std::vector<double> a, b;
        mw::razor::leggauss(24, a, b);
        return a;
    }();
    return x;
}
const std::vector<double> &gw24() {
    static const std::vector<double> w = [] {
        std::vector<double> a, b;
        mw::razor::leggauss(24, a, b);
        return b;
    }();
    return w;
}

// A row at z is on height k of the plan: `z == h`, or within the height's
// snapped window `lo <= z <= hi` when momwire#1860 L2 made the plan
// (`_on_window`).
bool on_height(const SheetPlan &plan, size_t k, double z) {
    if (plan.lo.empty()) return z == plan.heights[k];
    return z >= plan.lo[k] && z <= plan.hi[k];
}

// CPython's abs(complex): hypot.
double cabs(cd z) { return std::hypot(z.real(), z.imag()); }

// `_sheet_wavelength(k_p, k_m, r_lo)`.
double sheet_wavelength(double k_p, cd k_m, double r_lo) {
    double k = k_p;
    if (std::fabs(k_m.imag()) * r_lo < SHEET_DEAD) k = std::max(k, cabs(k_m));
    return 2.0 * M_PI / k;
}

struct Strip {
    double lo, hi;
    int64_t n;
};

// `_sheet_strip(k_p, k_m, d, i, axis, depth)`: false past a height sheet's
// reach.
bool sheet_strip(double k_p, cd k_m, double d, int i, bool rho_axis, double depth, Strip &st) {
    double lo, hi, wl;
    if (rho_axis) {
        if (i == 0) {
            lo = 0.0;
            hi = 0.5 * d;
        } else if (i == 1) {
            lo = 0.5 * d;
            hi = d;
        } else {
            lo = d * std::pow(2.0, static_cast<double>(i - 2));
            hi = d * std::pow(2.0, static_cast<double>(i - 1));
        }
        wl = sheet_wavelength(k_p, k_m, std::max(lo, d));
    } else {
        lo = d * std::pow(2.0, static_cast<double>(i));
        hi = d * std::pow(2.0, static_cast<double>(i + 1));
        if (depth < 0) {
            wl = sheet_wavelength(k_p, k_m, lo);
        } else {
            if (lo >= d + depth) return false;
            hi = std::min(hi, d + depth);
            wl = 2.0 * M_PI / cabs(k_m);
        }
    }
    st.lo = lo;
    st.hi = hi;
    st.n = std::max<int64_t>(1, static_cast<int64_t>(std::ceil((hi - lo) / (SHEET_WAVES * wl))));
    return true;
}

// `_sheet_axis`: the strips held once the axis reaches `reach`.
std::vector<Strip> sheet_axis(double k_p, cd k_m, double d, bool rho_axis, double reach, double depth) {
    std::vector<Strip> out;
    for (int i = 0;; i++) {
        Strip st;
        if (!sheet_strip(k_p, k_m, d, i, rho_axis, depth, st)) return out;
        out.push_back(st);
        if (st.hi >= reach) return out;
    }
}

// `_sheet_nodes_to`.
double sheet_nodes_to(double k_p, cd k_m, double d, double rho_max, double s_max, double depth) {
    int64_t n_r = 0, n_s = 0;
    for (const Strip &s : sheet_axis(k_p, k_m, d, true, rho_max, -1)) n_r += s.n;
    for (const Strip &s : sheet_axis(k_p, k_m, d, false, s_max, depth)) n_s += s.n;
    return static_cast<double>(n_r * n_s * SHEET_P * SHEET_P);
}

// --------------------------------------------------------------------------
// PlaneSheet

struct Cheb {
    double x[SHEET_P], bw[SHEET_P];
    Cheb() {
        for (int k = 0; k < SHEET_P; k++) {
            const double t = (static_cast<double>(2 * k + 1) * M_PI) / static_cast<double>(2 * SHEET_P);
            x[k] = -std::cos(t);
            bw[k] = ((k % 2) ? -1.0 : 1.0) * std::sin(t);
        }
    }
};
const Cheb &cheb() {
    static const Cheb c;
    return c;
}

// `PlaneSheet(..., family=)`: the six keys (nk 6, `KEY_RPOW`, the six
// twin), or the point-observer family (nk 4, `POINT_KEY_RPOW` all 2, the
// point twin; momwire#1653, as `_SHEET_FAMILIES["point"]`).
constexpr int64_t POINT_KEY_RPOW[ni_point::N_POINT_KEYS] = {2, 2, 2, 2};

class PlaneSheet {
  public:
    PlaneSheet(double k_p, cd k_m, double zp, bool height, double depth, bool point = false)
        : k_p_(k_p), k_m_(k_m), zp_(zp), d_(std::fabs(zp)), height_(height), depth_(height ? depth : -1),
          point_(point), nk_(point ? ni_point::N_POINT_KEYS : N_KEYS) {}

    // `cover(rho_max, s_max)`: grow by whole strips, evaluate the new cells.
    void cover(double rho_max, double s_max, int n_threads) {
        const std::vector<int> new_r = grow(true, rho_max);
        const std::vector<int> new_s = grow(false, s_max);
        const int n_r = static_cast<int>(strips_[0].size()), n_s = static_cast<int>(strips_[1].size());
        std::vector<std::pair<int, int>> pairs;
        for (int i = 0; i < n_r; i++)
            for (int j = 0; j < n_s; j++)
                if (std::count(new_r.begin(), new_r.end(), i) || std::count(new_s.begin(), new_s.end(), j))
                    pairs.emplace_back(i, j);
        if (pairs.empty()) return;
        const int p = SHEET_P;
        std::vector<double> rho_c, s_all;
        std::vector<std::ptrdiff_t> sizes;
        struct Place {
            int a, k;
            std::vector<int> s_ids;
        };
        std::vector<Place> place;
        for (const auto &ij : pairs) {
            std::vector<int> r_ids, s_ids;
            std::vector<double> rn, sn;
            nodes(true, ij.first, r_ids, rn);
            nodes(false, ij.second, s_ids, sn);
            for (size_t k = 0; k < rn.size(); k++) {
                rho_c.push_back(rn[k]);
                sizes.push_back(static_cast<std::ptrdiff_t>(sn.size()));
                s_all.insert(s_all.end(), sn.begin(), sn.end());
                place.push_back(Place{r_ids[k / p], static_cast<int>(k % p), s_ids});
            }
        }
        const std::ptrdiff_t nc = static_cast<std::ptrdiff_t>(rho_c.size());
        std::vector<std::ptrdiff_t> offsets(static_cast<size_t>(nc + 1), 0);
        for (std::ptrdiff_t c = 0; c < nc; c++) offsets[c + 1] = offsets[c] + sizes[c];
        const size_t n = s_all.size();
        std::vector<double> z(n), zq(n);
        for (size_t i = 0; i < n; i++) {
            if (height_) {
                z[i] = zp_;
                zq[i] = std::min(zp_ - s_all[i], 0.0);
            } else {
                z[i] = std::max(zp_ + s_all[i], 0.0);
                zq[i] = zp_;
            }
        }
        const size_t nk = static_cast<size_t>(nk_);
        std::vector<cd> vals(n * nk);
        if (point_)
            ni_point::point_columns(k_p_, k_m_, rho_c.data(), offsets.data(), nc, z.data(), zq.data(),
                                    static_cast<std::ptrdiff_t>(n), LAM_MULT, COLUMN_P, DETOUR, n_threads,
                                    gx24().data(), gw24().data(), 24, vals.data());
        else
            ni_core::six_columns(k_p_, k_m_, rho_c.data(), offsets.data(), nc, z.data(), zq.data(),
                                 static_cast<std::ptrdiff_t>(n), LAM_MULT, COLUMN_P, DETOUR, n_threads,
                                 gx24().data(), gw24().data(), 24, 0, nullptr, vals.data());
        const int64_t *rpow = point_ ? POINT_KEY_RPOW : KEY_RPOW;
        // `vals[:, cols] *= f`, f = R ** pw (numpy's complex by real-as-complex
        // product: each part one rounding).
        size_t i = 0;
        for (std::ptrdiff_t c = 0; c < nc; c++)
            for (std::ptrdiff_t q = 0; q < sizes[c]; q++, i++) {
                const double Rn = std::hypot(rho_c[c], z[i] - zq[i]);
                const double f2 = Rn * Rn;
                for (size_t k = 0; k < nk; k++) {
                    const double f = rpow[k] == 1 ? Rn : f2;
                    cd &v = vals[i * nk + k];
                    v = cd(mw_fma::exact(v.real(), f, -(v.imag() * 0.0)), mw_fma::exact(v.real(), 0.0, v.imag() * f));
                }
            }
        std::map<std::pair<int, int>, std::vector<cd>> blocks;
        for (std::ptrdiff_t c = 0; c < nc; c++) {
            const Place &pl = place[static_cast<size_t>(c)];
            for (size_t q = 0; q < pl.s_ids.size(); q++) {
                std::vector<cd> &blk = blocks[{pl.a, pl.s_ids[q]}];
                if (blk.empty()) blk.assign(static_cast<size_t>(p * p) * nk, cd(0, 0));
                for (int ks = 0; ks < p; ks++)
                    for (size_t k = 0; k < nk; k++)
                        blk[(static_cast<size_t>(pl.k) * p + ks) * nk + k] =
                            vals[(static_cast<size_t>(offsets[c]) + q * p + ks) * nk + k];
            }
        }
        for (auto &kv : blocks) {
            off_[kv.first] = static_cast<int64_t>(vals_.size() / nk);
            vals_.insert(vals_.end(), kv.second.begin(), kv.second.end());
        }
        flat_ok_ = false;
        grown_ = true;
        mw_times::count_built();
    }

    // The executable's store (`somm_core::disk_read` / `disk_write`; off in
    // the extension, which keeps its sheets in process across renders as
    // `g_sheets` does here). A sheet is its strips (a pure function of the
    // key and the strip's index, recomputed and checked on read), its
    // blocks' offsets and its node values: a node's value never depends on
    // how far its sheet was grown, so a stored sheet serves the rows a fresh
    // one would, bit for bit, and a run that grows it writes it back.
    // MWNISHEET1: magic, the key's bits, nk, the strip counts and strips,
    // the offsets, the values, an FNV-1a over all of it. Any mismatch is a
    // miss.
    bool grown() const { return grown_; }
    PlaneSheet blank() const { return PlaneSheet(k_p_, k_m_, zp_, height_, depth_, point_); }
    std::string serialize() const {
        std::string b(SHEET_MAGIC);
        put_key(b);
        put(b, static_cast<int64_t>(nk_));
        for (int ax = 0; ax < 2; ax++) {
            put(b, static_cast<uint64_t>(strips_[ax].size()));
            for (const Strip &st : strips_[ax]) {
                put(b, st.lo);
                put(b, st.hi);
                put(b, st.n);
            }
        }
        put(b, static_cast<uint64_t>(off_.size()));
        for (const auto &kv : off_) {
            put(b, static_cast<int64_t>(kv.first.first));
            put(b, static_cast<int64_t>(kv.first.second));
            put(b, kv.second);
        }
        put(b, static_cast<uint64_t>(vals_.size()));
        b.append(reinterpret_cast<const char *>(vals_.data()), vals_.size() * sizeof(cd));
        put(b, somm_core::disk_hash(b));
        return b;
    }
    // A stored sheet into this fresh one (false, and this one untouched in
    // what it serves: the file is not this sheet's whole state).
    bool restore(const std::string &b) {
        const size_t m = sizeof(SHEET_MAGIC) - 1;
        if (b.size() < m + sizeof(uint64_t) || b.compare(0, m, SHEET_MAGIC) != 0) return false;
        uint64_t sum;
        std::memcpy(&sum, b.data() + b.size() - sizeof sum, sizeof sum);
        if (somm_core::disk_hash(b.substr(0, b.size() - sizeof sum)) != sum) return false;
        std::string mine;
        put_key(mine);
        if (b.compare(m, mine.size(), mine) != 0) return false;
        size_t at = m + mine.size();
        int64_t nk;
        if (!get(b, at, nk) || nk != nk_) return false;
        std::vector<Strip> strips[2];
        std::vector<Cell> cells[2];
        for (int ax = 0; ax < 2; ax++) {
            uint64_t ns;
            if (!get(b, at, ns) || ns > 4096) return false;
            const bool rho_axis = ax == 0;
            for (uint64_t i = 0; i < ns; i++) {
                Strip f, st;
                if (!get(b, at, f.lo) || !get(b, at, f.hi) || !get(b, at, f.n)) return false;
                if (!sheet_strip(k_p_, k_m_, d_, static_cast<int>(i), rho_axis, rho_axis ? -1 : depth_, st))
                    return false;
                if (bits(f.lo) != bits(st.lo) || bits(f.hi) != bits(st.hi) || f.n != st.n) return false;
                strips[ax].push_back(st);
                push_cells(cells[ax], st, static_cast<int>(i));
            }
            if (cells[ax].empty()) return false;
        }
        const size_t n_r = cells[0].size(), n_s = cells[1].size();
        const size_t blk = static_cast<size_t>(SHEET_P * SHEET_P) * static_cast<size_t>(nk_);
        uint64_t n_off;
        if (!get(b, at, n_off) || n_off != n_r * n_s) return false;  // every cell's block
        std::map<std::pair<int, int>, int64_t> off;
        for (uint64_t q = 0; q < n_off; q++) {
            int64_t i, j, o;
            if (!get(b, at, i) || !get(b, at, j) || !get(b, at, o)) return false;
            if (i < 0 || j < 0 || static_cast<size_t>(i) >= n_r || static_cast<size_t>(j) >= n_s || o < 0)
                return false;
            off[{static_cast<int>(i), static_cast<int>(j)}] = o;
        }
        if (off.size() != n_off) return false;
        uint64_t nv;
        if (!get(b, at, nv) || nv > (b.size() - at) / sizeof(cd) || nv % static_cast<uint64_t>(nk_) != 0) return false;
        for (const auto &kv : off)
            if (static_cast<uint64_t>(kv.second) * static_cast<uint64_t>(nk_) + blk > nv) return false;
        if (at + nv * sizeof(cd) + sizeof(uint64_t) != b.size()) return false;
        std::vector<cd> vals(nv);
        std::memcpy(vals.data(), b.data() + at, nv * sizeof(cd));
        for (int ax = 0; ax < 2; ax++) {
            strips_[ax] = std::move(strips[ax]);
            cells_[ax] = std::move(cells[ax]);
        }
        off_ = std::move(off);
        vals_ = std::move(vals);
        flat_ok_ = false;
        grown_ = false;
        return true;
    }
    // The strips held on each axis (a stored sheet that holds at least as
    // many on both is not overwritten by this one).
    size_t n_strips(int ax) const { return strips_[ax].size(); }
    std::string file_name() const {
        std::string kb;
        put_key(kb);
        char buf[48];
        std::snprintf(buf, sizeof buf, "nisheet-%016llx.grid", static_cast<unsigned long long>(somm_core::disk_hash(kb)));
        return buf;
    }
    void stored() { grown_ = false; }

    // `out` is (m, nk) row-major (for the six keys, a Six is N_KEYS
    // contiguous complexes), and grid_sheet writes only rows idx: in place.
    void interpolate(const double *sub, std::ptrdiff_t m, const std::vector<std::ptrdiff_t> &idx,
                     cd *out, int n_threads) {
        if (!flat_ok_) flatten();
        ni_core::grid_sheet(sub, m, idx.data(), static_cast<std::ptrdiff_t>(idx.size()), zp_, height_,
                            rho_edges_.data(), static_cast<std::ptrdiff_t>(rho_edges_.size() - 1),
                            s_edges_.data(), static_cast<std::ptrdiff_t>(s_edges_.size() - 1),
                            cell_off_.data(), cheb().x, cheb().bw, SHEET_P, vals_.data(), out, n_threads,
                            point_ ? POINT_KEY_RPOW : KEY_RPOW, nk_, false);
    }

  private:
    struct Cell {
        double a, b;
        int strip;
    };
    double k_p_;
    cd k_m_;
    double zp_, d_;
    bool height_;
    double depth_;
    bool point_;
    int nk_;
    std::vector<Strip> strips_[2];  // rho, s
    std::vector<Cell> cells_[2];
    std::map<std::pair<int, int>, int64_t> off_;
    std::vector<cd> vals_;
    bool flat_ok_ = false;
    std::vector<double> rho_edges_, s_edges_;
    std::vector<int64_t> cell_off_;
    bool grown_ = false;  // cells evaluated since the sheet was read or stored

    static constexpr char SHEET_MAGIC[] = "MWNISHEET1\n";
    template <class T>
    static void put(std::string &b, const T &v) {
        b.append(reinterpret_cast<const char *>(&v), sizeof(T));
    }
    template <class T>
    static bool get(const std::string &b, size_t &at, T &v) {
        if (at > b.size() || b.size() - at < sizeof(T)) return false;
        std::memcpy(&v, b.data() + at, sizeof(T));
        at += sizeof(T);
        return true;
    }
    // what a node depends on (`g_sheets`' key), exact bits
    void put_key(std::string &b) const {
        put(b, static_cast<uint8_t>(point_));
        put(b, static_cast<uint8_t>(height_));
        put(b, depth_);
        put(b, k_p_);
        put(b, k_m_.real());
        put(b, k_m_.imag());
        put(b, zp_);
    }

    // a strip's cells, in `grow`'s order and arithmetic
    static void push_cells(std::vector<Cell> &cells, const Strip &st, int i) {
        for (int64_t q = 0; q < st.n; q++) {
            const double a = st.lo + (st.hi - st.lo) * static_cast<double>(q) / static_cast<double>(st.n);
            const double b = q == st.n - 1 ? st.hi
                                           : st.lo + (st.hi - st.lo) * static_cast<double>(q + 1) /
                                                         static_cast<double>(st.n);
            cells.push_back(Cell{a, b, i});
        }
    }

    std::vector<int> grow(bool rho_axis, double reach) {
        std::vector<Strip> &have = strips_[rho_axis ? 0 : 1];
        const std::vector<Strip> want = sheet_axis(k_p_, k_m_, d_, rho_axis, reach, rho_axis ? -1 : depth_);
        std::vector<int> fresh;
        for (size_t i = have.size(); i < want.size(); i++) {
            fresh.push_back(static_cast<int>(i));
            const Strip &st = want[i];
            have.push_back(st);
            push_cells(cells_[rho_axis ? 0 : 1], st, static_cast<int>(i));
        }
        return fresh;
    }

    void nodes(bool rho_axis, int strip, std::vector<int> &ids, std::vector<double> &pts) const {
        const std::vector<Cell> &cells = cells_[rho_axis ? 0 : 1];
        for (size_t c = 0; c < cells.size(); c++) {
            if (cells[c].strip != strip) continue;
            ids.push_back(static_cast<int>(c));
            const double a = cells[c].a, b = cells[c].b;
            const double mid = 0.5 * (a + b), half = 0.5 * (b - a);
            for (int k = 0; k < SHEET_P; k++) pts.push_back(mid + half * cheb().x[k]);
        }
    }

    void flatten() {
        rho_edges_.clear();
        s_edges_.clear();
        for (const Cell &c : cells_[0]) rho_edges_.push_back(c.a);
        rho_edges_.push_back(cells_[0].back().b);
        for (const Cell &c : cells_[1]) s_edges_.push_back(c.a);
        s_edges_.push_back(cells_[1].back().b);
        const size_t n_r = cells_[0].size(), n_s = cells_[1].size();
        cell_off_.assign(n_r * n_s, 0);
        for (const auto &kv : off_)
            cell_off_[static_cast<size_t>(kv.first.first) * n_s + static_cast<size_t>(kv.first.second)] = kv.second;
        flat_ok_ = true;
    }
};

// `_plane_sheet`: the process's sheets, keyed by what a node depends on (a
// node's value never depends on how far its sheet was grown).
std::mutex g_sheet_mutex;
std::map<std::tuple<bool, bool, double, double, double, double, double>, std::unique_ptr<PlaneSheet>>
    g_sheets;

// A sheet new to this process starts from the executable's store when it
// holds one (`PlaneSheet::restore`).
PlaneSheet &plane_sheet(double k_p, cd k_m, double zp, bool height, double depth, bool point = false) {
    const auto key = std::make_tuple(point, height, height ? depth : -1.0, k_p, k_m.real(), k_m.imag(), zp);
    auto it = g_sheets.find(key);
    if (it == g_sheets.end()) {
        std::unique_ptr<PlaneSheet> sh(new PlaneSheet(k_p, k_m, zp, height, depth, point));
        std::string b;
        if (somm_core::disk_read(sh->file_name(), b)) {
            if (sh->restore(b))
                mw_times::count_disk();
            else
                sh.reset(new PlaneSheet(k_p, k_m, zp, height, depth, point));
        }
        it = g_sheets.emplace(key, std::move(sh)).first;
    }
    return *it->second;
}

// After a `cover` that evaluated cells, the sheet back to the store -- unless
// the stored one (another run's) already holds as many strips on both axes.
void store_sheet(PlaneSheet &sh) {
    if (!sh.grown()) return;
    const std::string name = sh.file_name();
    std::string b;
    if (somm_core::disk_read(name, b)) {
        PlaneSheet other = sh.blank();
        if (other.restore(b) && other.n_strips(0) >= sh.n_strips(0) && other.n_strips(1) >= sh.n_strips(1)) {
            sh.stored();
            return;
        }
    }
    somm_core::disk_write(name, sh.serialize());
    sh.stored();
}

// --------------------------------------------------------------------------
// Cone sheets (momwire#1595 option A): `ConeSheet`, `_cone_sheet` and their
// constants, the Python block comment's layout step for step.

constexpr double CONE_BETA_MIN = 1e-6;
constexpr double CONE_FAN_REL = 1e-4;
constexpr double CONE_FAN_ERR = 1e-12;
constexpr double CONE_MARGIN = 1e-9;
constexpr double CONE_FOLD_D = 8.0;
constexpr double CONE_SPLIT_U = 4.0;
constexpr double CONE_ROW_INTERP = 0.1;
constexpr double CONE_ROW_WORTH = 1.0 / 20.0;
constexpr int CONE_D_STEPS = 8;
constexpr int CONE_P = 12;
// `_CONE_FAN_PS`, `_CONE_FAN_E`, `_CONE_FAN_TOL`.
constexpr int CONE_FAN_PS[6] = {2, 3, 4, 6, 8, 12};
constexpr double CONE_FAN_E[6] = {0.12, 0.018, 2.5e-3, 1e-4, 4e-6, 0.0};
constexpr double CONE_FAN_TOL = 2e-10;
// `_CONE_INDEX_BINS`, `_CONE_INDEX_SLACK` (momwire#2234, `_ConeIndex`).
constexpr int CONE_INDEX_BINS = 64;
constexpr double CONE_INDEX_SLACK = 1e-9;

// `_use_cone`'s switch: MOMWIRE_NEAR_INTERFACE_CONE=0 is the exact route
// for every cone row, as on the Python side.
bool use_cone() {
    const char *v = std::getenv("MOMWIRE_NEAR_INTERFACE_CONE");
    return !(v != nullptr && std::string(v) == "0");
}

// `_pow2_at_least`.
double pow2_at_least(double x) {
    double v = 1.0;
    while (v < x) v *= 2.0;
    while (v * 0.5 >= x) v *= 0.5;
    return v;
}

// `_cone_d`.
double cone_d(double zf, double a) { return pow2_at_least(std::max(CONE_FOLD_D * a, 2.0 * std::fabs(zf))); }

// `_cone_u`.
double cone_u(double rho, double a) { return std::sqrt((rho - a) * (rho + a)); }

// `_cone_u_strip`.
Strip cone_u_strip(double k_p, cd k_m, double d, int i) {
    Strip st;
    sheet_strip(k_p, k_m, d, i, true, -1, st);
    if (i >= 2 && st.hi <= CONE_SPLIT_U * d) st.n = std::max<int64_t>(st.n, 2);
    return st;
}

// `_cone_columns`: (columns, corner columns) of one surface reaching u_reach.
std::pair<int64_t, int64_t> cone_columns(double k_p, cd k_m, double d, double u_reach) {
    int64_t cols = 0, corner = 0;
    for (int i = 0;; i++) {
        const Strip st = cone_u_strip(k_p, k_m, d, i);
        cols += st.n * CONE_P;
        if (i < 2) corner += st.n * CONE_P;
        if (st.hi >= u_reach) return {cols, corner};
    }
}

// `_cheb(p)` at any p. The cosines and sines are libm's SCALAR ones (numpy's
// on the Python side are): through a volatile pointer, so the loop cannot be
// vectorised onto a vector libm, whose last bit differs and moved ~1 node in
// 8 of a p = 12 table by an ulp when it was.
void cheb_p(int p, std::vector<double> &x, std::vector<double> &bw) {
    double (*volatile cos_fn)(double) = static_cast<double (*)(double)>(std::cos);
    double (*volatile sin_fn)(double) = static_cast<double (*)(double)>(std::sin);
    x.resize(static_cast<size_t>(p));
    bw.resize(static_cast<size_t>(p));
    for (int k = 0; k < p; k++) {
        const double t = (static_cast<double>(2 * k + 1) * M_PI) / static_cast<double>(2 * p);
        x[static_cast<size_t>(k)] = -cos_fn(t);
        bw[static_cast<size_t>(k)] = ((k % 2) ? -1.0 : 1.0) * sin_fn(t);
    }
}

class ConeSheet {
  public:
    ConeSheet(double k_p, cd k_m, double d, double zf, double beta, double a, const std::vector<double> &zs, int p)
        : k_p_(k_p), k_m_(k_m), d_(d), zf_(zf), beta_(beta), a_(a), zs_(zs), p_(p) {
        cheb_p(p_, x_, bw_);
        for (double z : zs_) far_.push_back(z >= d_);
        for (char f : far_) n_far_ += f ? 1 : 0;
    }

    // `ConeSheet.cover` / `_cover`.
    void cover(double u_max, int n_threads) {
        std::vector<size_t> fresh;
        while (strips_.empty() || strips_.back().hi < u_max) {
            const int i = static_cast<int>(strips_.size());
            const Strip st = cone_u_strip(k_p_, k_m_, d_, i);
            strips_.push_back(st);
            for (int64_t q = 0; q < st.n; q++) {
                const double a = st.lo + (st.hi - st.lo) * static_cast<double>(q) / static_cast<double>(st.n);
                const double b = q == st.n - 1 ? st.hi
                                               : st.lo + (st.hi - st.lo) * static_cast<double>(q + 1) /
                                                             static_cast<double>(st.n);
                fresh.push_back(cells_.size());
                cells_.push_back(Cell{a, b, i});
            }
        }
        if (fresh.empty()) return;
        const size_t n_z = zs_.size(), p = static_cast<size_t>(p_);
        std::vector<double> u_c, rho_c, zq_c;
        std::vector<char> corner;
        for (size_t c : fresh) {
            const Cell &cl = cells_[c];
            const double mid = 0.5 * (cl.a + cl.b), half = 0.5 * (cl.b - cl.a);
            for (size_t k = 0; k < p; k++) {
                const double u = mid + half * x_[k];
                u_c.push_back(u);
                corner.push_back(cl.strip < 2);
            }
        }
        const size_t nc = u_c.size();
        std::vector<std::ptrdiff_t> offsets(nc + 1, 0);
        for (size_t c = 0; c < nc; c++) {
            rho_c.push_back(std::hypot(u_c[c], a_));
            const double v = zf_ + beta_ * u_c[c];
            zq_c.push_back(v < 0.0 ? v : 0.0);
            offsets[c + 1] = offsets[c] + static_cast<std::ptrdiff_t>(corner[c] ? n_far_ : n_z);
        }
        const size_t m = static_cast<size_t>(offsets[nc]);
        std::vector<double> z(m), zq(m);
        for (size_t c = 0, i = 0; c < nc; c++)
            for (size_t j = 0; j < n_z; j++) {
                if (corner[c] && !far_[j]) continue;
                z[i] = zs_[j];
                zq[i] = zq_c[c];
                i++;
            }
        std::vector<cd> vals(m * N_KEYS);
        // `**_columns_lanes_kw()`: the factored route when the fill has
        // momwire#1860 L1 on
        ni_core::six_columns(k_p_, k_m_, rho_c.data(), offsets.data(), static_cast<std::ptrdiff_t>(nc), z.data(),
                             zq.data(), static_cast<std::ptrdiff_t>(m), LAM_MULT, COLUMN_P, DETOUR, n_threads,
                             gx24().data(), gw24().data(), 24, 0, nullptr, vals.data(), true, true,
                             active_features().factored_columns);
        // `vals[:, cols] *= f`, f = R ** pw with R = hypot(u, z + d) (numpy's
        // complex by real-as-complex product: each part one rounding).
        for (size_t c = 0, i = 0; c < nc; c++)
            for (std::ptrdiff_t q = offsets[c]; q < offsets[c + 1]; q++, i++) {
                const double Rn = std::hypot(u_c[c], z[i] + d_);
                const double f2 = Rn * Rn;
                for (int k = 0; k < N_KEYS; k++) {
                    const double f = KEY_RPOW[k] == 1 ? Rn : f2;
                    cd &v = vals[i * N_KEYS + k];
                    v = cd(mw_fma::exact(v.real(), f, -(v.imag() * 0.0)), mw_fma::exact(v.real(), 0.0, v.imag() * f));
                }
            }
        // [node][height][key], the corner columns' near heights zero.
        const size_t base = vals_.size();
        vals_.resize(base + nc * n_z * N_KEYS, cd(0.0, 0.0));
        for (size_t c = 0; c < nc; c++) {
            size_t i = static_cast<size_t>(offsets[c]);
            for (size_t j = 0; j < n_z; j++) {
                if (corner[c] && !far_[j]) continue;
                for (int k = 0; k < N_KEYS; k++) vals_[base + (c * n_z + j) * N_KEYS + k] = vals[i * N_KEYS + k];
                i++;
            }
        }
        flat_ok_ = false;
    }

    // `ConeSheet.interpolate`: out (n, N_KEYS) at rows (u[r], zs[zi[r]]).
    void interpolate(const std::vector<double> &u, const std::vector<int64_t> &zi, std::vector<cd> &out,
                     int n_threads) {
        if (!flat_ok_) {
            edges_.clear();
            off_.clear();
            for (size_t c = 0; c < cells_.size(); c++) {
                edges_.push_back(cells_[c].a);
                off_.push_back(static_cast<int64_t>(c) * p_);
            }
            edges_.push_back(cells_.back().b);
            flat_ok_ = true;
        }
        out.assign(u.size() * N_KEYS, cd(0.0, 0.0));
        ni_core::cone_line(u.data(), zi.data(), static_cast<std::ptrdiff_t>(u.size()), zs_.data(),
                           static_cast<std::ptrdiff_t>(zs_.size()), d_, edges_.data(),
                           static_cast<std::ptrdiff_t>(cells_.size()), off_.data(), x_.data(), bw_.data(), p_,
                           vals_.data(), out.data(), n_threads, KEY_RPOW, N_KEYS);
    }

    // The table (`cone_table`, TEST-ONLY).
    void table(std::vector<double> &u_edges, std::vector<cd> &vals) const {
        u_edges.clear();
        for (const Cell &c : cells_) u_edges.push_back(c.a);
        if (!cells_.empty()) u_edges.push_back(cells_.back().b);
        vals = vals_;
    }

  private:
    struct Cell {
        double a, b;
        int strip;
    };
    double k_p_;
    cd k_m_;
    double d_, zf_, beta_, a_;
    std::vector<double> zs_;
    int p_;
    std::vector<double> x_, bw_;
    std::vector<char> far_;
    size_t n_far_ = 0;
    std::vector<Strip> strips_;
    std::vector<Cell> cells_;
    std::vector<cd> vals_;
    bool flat_ok_ = false;
    std::vector<double> edges_;
    std::vector<int64_t> off_;
};

// `_cone_sheet`: the process's cone sheets, keyed by what a node depends on.
using ConeKey = std::pair<std::tuple<int, double, double, double, double, double, double, double>, std::vector<double>>;
std::map<ConeKey, std::unique_ptr<ConeSheet>> g_cones;

ConeSheet &cone_sheet(double k_p, cd k_m, const Cone &c, double beta, double a, int p) {
    const ConeKey key{std::make_tuple(p, k_p, k_m.real(), k_m.imag(), c.d, c.zf, beta, a), c.zs};
    auto it = g_cones.find(key);
    if (it == g_cones.end())
        it = g_cones.emplace(key, std::unique_ptr<ConeSheet>(new ConeSheet(k_p, k_m, c.d, c.zf, beta, a, c.zs, p)))
                 .first;
    return *it->second;
}

// --------------------------------------------------------------------------
// The column twin over a row set (`_column_twin`, `_column_blocks`,
// `_refuse_bad_members`).

// `near_interface_six_columns(..., **_columns_lanes_kw())`: the twin itself,
// on the factored route when the fill has momwire#1860 L1 on.
void twin_call(const Evaluator &ev, const std::vector<double> &rho_c, const std::vector<std::ptrdiff_t> &offsets,
               const std::vector<double> &zs, const std::vector<double> &zps, ni_core::ColumnCache *cache, cd *vals) {
    ni_core::six_columns(ev.k_p, ev.k_m, rho_c.data(), offsets.data(), static_cast<std::ptrdiff_t>(rho_c.size()),
                         zs.data(), zps.data(), static_cast<std::ptrdiff_t>(zs.size()), LAM_MULT, COLUMN_P, DETOUR,
                         ev.n_threads, gx24().data(), gw24().data(), 24, ev.cancel_flag, cache, vals, true, true,
                         active_features().factored_columns);
}

#include "_crossing_cheb_inline.h"  // `crossing_cheb`'s table (namespace `xcheb`)

// momwire#1860 L5 (`crossing_table`): `_twin_columns`' table, its constants
// and its cache. The grid is fixed in free-space wavelengths, so its node
// count does not depend on the deck; a fill takes it when one twin call's own
// rows inside it would cost the twin more than building it.
constexpr double CROSSING_TABLE_D = 0.01, CROSSING_TABLE_ZFAC = 0.5;
constexpr double CROSSING_TABLE_EXTENT[3] = {0.5, 0.25, 0.06};
constexpr double CROSSING_TABLE_SETUP = 68.0, CROSSING_TABLE_NODE = 1.1;
constexpr size_t CROSSING_TABLE_CACHE_MAX = 8;

// `crossing_table_grid(k_p)`: the spacing h (metres) and node counts n.
void crossing_table_grid(double k_p, double h[3], std::ptrdiff_t n[3]) {
    const double lam0 = 2.0 * M_PI / k_p;
    const double step[3] = {CROSSING_TABLE_D, CROSSING_TABLE_D, CROSSING_TABLE_D * CROSSING_TABLE_ZFAC};
    for (int a = 0; a < 3; a++) {
        n[a] = static_cast<std::ptrdiff_t>(std::nearbyint(CROSSING_TABLE_EXTENT[a] / step[a])) + 1;
        h[a] = step[a] * lam0;
    }
}

// `_crossing_table_vals`: the process's tables, the last
// CROSSING_TABLE_CACHE_MAX used kept. A node's value depends on its key
// alone (the other parts of Python's key are this file's constants), so
// sharing a table across fills cannot move a bit.
using Table = std::shared_ptr<const std::vector<cd>>;
std::mutex g_crossing_mutex;
std::list<std::pair<std::array<uint64_t, 3>, Table>> g_crossing_tables;  // most recent first

Table crossing_table(const Evaluator &ev, const double h[3], const std::ptrdiff_t n[3]) {
    const std::array<uint64_t, 3> key{bits(ev.k_p), bits(ev.k_m.real()), bits(ev.k_m.imag())};
    std::lock_guard<std::mutex> lock(g_crossing_mutex);
    for (auto it = g_crossing_tables.begin(); it != g_crossing_tables.end(); ++it)
        if (it->first == key) {
            g_crossing_tables.splice(g_crossing_tables.begin(), g_crossing_tables, it);
            return it->second;
        }
    auto vals = std::make_shared<std::vector<cd>>(static_cast<size_t>(n[0] * n[1] * n[2]) * N_KEYS);
    ni_core::crossing_table_build(ev.k_p, ev.k_m, h, n, LAM_MULT, COLUMN_P, DETOUR, ev.n_threads, gx24().data(),
                                  gw24().data(), 24, ev.cancel_flag, vals->data());
    g_crossing_tables.emplace_front(key, std::move(vals));
    while (g_crossing_tables.size() > CROSSING_TABLE_CACHE_MAX) g_crossing_tables.pop_back();
    return g_crossing_tables.front().second;
}

bool g_crossing_taken = false;  // `_CrossingFill.taken`, this fill's

// `_twin_columns(k_p, k_m, rho_c, offsets, zs, zps, lam_mult, cache)`: the
// twin, or with momwire#1860 L5 on and taken in this fill, the table for the
// members inside its extents and the twin for the rest.
void twin_columns(const Evaluator &ev, const std::vector<double> &rho_c, const std::vector<std::ptrdiff_t> &offsets,
                  const std::vector<double> &zs, const std::vector<double> &zps, ni_core::ColumnCache *cache,
                  cd *vals) {
    if (!active_features().crossing_table) return twin_call(ev, rho_c, offsets, zs, zps, cache, vals);
    double h[3];
    std::ptrdiff_t n[3];
    crossing_table_grid(ev.k_p, h, n);
    double lim[3];
    for (int a = 0; a < 3; a++) lim[a] = h[a] * static_cast<double>(n[a] - 1);
    const size_t nc = rho_c.size(), m = zs.size();
    std::vector<char> inside(m, 0);
    std::vector<int64_t> cnt_in(nc, 0);
    int64_t n_in = 0;
    for (size_t c = 0; c < nc; c++)
        for (std::ptrdiff_t j = offsets[c]; j < offsets[c + 1]; j++) {
            const size_t q = static_cast<size_t>(j);
            const bool in = rho_c[c] <= lim[0] && zs[q] <= lim[1] && -zps[q] <= lim[2];
            inside[q] = in;
            cnt_in[c] += in;
            n_in += in;
        }
    if (!g_crossing_taken) {
        // A call takes the table on its OWN rows inside the extents (what an
        // earlier call spent on the twin is spent); once one has, the fill
        // keeps it.
        double cost = 0.0;
        if (n_in) {
            int64_t cols_in = 0;
            for (size_t c = 0; c < nc; c++) cols_in += cnt_in[c] > 0;
            cost = static_cast<double>(cols_in) * CROSSING_TABLE_SETUP + static_cast<double>(n_in);
        }
        if (n_in && cost >= static_cast<double>(n[0]) * CROSSING_TABLE_SETUP +
                                CROSSING_TABLE_NODE * static_cast<double>(n[0] * n[1] * n[2]))
            g_crossing_taken = true;
        else
            return twin_call(ev, rho_c, offsets, zs, zps, cache, vals);
    }
    if (!n_in) return twin_call(ev, rho_c, offsets, zs, zps, cache, vals);
    const Table tab = crossing_table(ev, h, n);
    std::vector<double> ir, iz, izp;
    std::vector<size_t> ipos;
    ir.reserve(static_cast<size_t>(n_in));
    for (size_t c = 0; c < nc; c++)
        for (std::ptrdiff_t j = offsets[c]; j < offsets[c + 1]; j++) {
            const size_t q = static_cast<size_t>(j);
            if (!inside[q]) continue;
            ir.push_back(rho_c[c]);
            iz.push_back(zs[q]);
            izp.push_back(zps[q]);
            ipos.push_back(q);
        }
    std::vector<cd> got(ir.size() * N_KEYS);
    ni_core::crossing_table_lookup(ev.k_p, ev.k_m, h, n, tab->data(), ir.data(), iz.data(), izp.data(),
                                   static_cast<std::ptrdiff_t>(ir.size()), ev.n_threads, got.data());
    for (size_t r = 0; r < ipos.size(); r++)
        for (int k = 0; k < N_KEYS; k++) vals[ipos[r] * N_KEYS + k] = got[r * N_KEYS + k];
    if (static_cast<size_t>(n_in) == m) return;
    // The rest: the columns with a member left, in order, each its members
    // left in order.
    std::vector<double> r2, z2, zp2;
    std::vector<std::ptrdiff_t> off2(1, 0);
    std::vector<size_t> rpos;
    for (size_t c = 0; c < nc; c++) {
        if ((offsets[c + 1] - offsets[c]) - cnt_in[c] <= 0) continue;
        r2.push_back(rho_c[c]);
        for (std::ptrdiff_t j = offsets[c]; j < offsets[c + 1]; j++) {
            const size_t q = static_cast<size_t>(j);
            if (inside[q]) continue;
            z2.push_back(zs[q]);
            zp2.push_back(zps[q]);
            rpos.push_back(q);
        }
        off2.push_back(static_cast<std::ptrdiff_t>(z2.size()));
    }
    std::vector<cd> rest(z2.size() * N_KEYS);
    twin_call(ev, r2, off2, z2, zp2, cache, rest.data());
    for (size_t r = 0; r < rpos.size(); r++)
        for (int k = 0; k < N_KEYS; k++) vals[rpos[r] * N_KEYS + k] = rest[r * N_KEYS + k];
}

void column_twin(const Evaluator &ev, const double *sub, size_t m, const int64_t *labels,
                 ni_core::ColumnCache *cache, Six *out) {
    if (m == 0) return;
    // Groups: (label, rho) with -0.0 == 0.0, in first-seen order.
    struct GKey {
        int64_t lab;
        uint64_t r;
        bool operator<(const GKey &o) const { return lab != o.lab ? lab < o.lab : r < o.r; }
    };
    std::map<GKey, size_t> gid_of;
    std::vector<size_t> gid(m);
    std::vector<double> rho_c;
    std::vector<std::ptrdiff_t> sizes;
    for (size_t i = 0; i < m; i++) {
        const GKey k{labels ? labels[i] : 0, bits(sub[3 * i] + 0.0)};
        auto it = gid_of.find(k);
        if (it == gid_of.end()) {
            it = gid_of.emplace(k, rho_c.size()).first;
            rho_c.push_back(sub[3 * i]);
            sizes.push_back(0);
        }
        gid[i] = it->second;
        sizes[it->second]++;
    }
    const size_t nc = rho_c.size();
    std::vector<std::ptrdiff_t> offsets(nc + 1, 0);
    for (size_t c = 0; c < nc; c++) offsets[c + 1] = offsets[c] + sizes[c];
    std::vector<std::ptrdiff_t> fill(offsets.begin(), offsets.end() - 1);
    std::vector<size_t> member_order(m);
    for (size_t i = 0; i < m; i++) member_order[static_cast<size_t>(fill[gid[i]]++)] = i;
    std::vector<double> zs(m), zps(m);
    for (size_t j = 0; j < m; j++) {
        zs[j] = sub[3 * member_order[j] + 1];
        zps[j] = sub[3 * member_order[j] + 2];
    }
    // `_refuse_bad_members`, in the walk's words.
    for (size_t j = 0; j < m; j++)
        if (zs[j] < 0.0 || zps[j] > 0.0)
            throw std::invalid_argument("need z >= 0 >= zp, got (" + py_repr(zs[j]) + ", " +
                                        py_repr(zps[j]) + ")");
    {
        size_t j = 0;
        for (size_t c = 0; c < nc; c++)
            for (std::ptrdiff_t q = 0; q < sizes[c]; q++, j++) {
                const double s = zs[j] - zps[j];
                if (rho_c[c] < 0.0 || s + rho_c[c] <= 0.0)
                    throw std::invalid_argument("need R > 0, got rho=" + py_repr(rho_c[c]) +
                                                ", s=" + py_repr(s));
            }
    }
    std::vector<cd> vals(m * N_KEYS);
    twin_columns(ev, rho_c, offsets, zs, zps, cache, vals.data());
    for (size_t j = 0; j < m; j++)
        for (int k = 0; k < N_KEYS; k++) out[member_order[j]][k] = vals[j * N_KEYS + k];
}

}  // namespace

// --------------------------------------------------------------------------

void cone_table(double k_p, cd k_m, double d, double zf, double beta, double a,
                const std::vector<double> &zs, int p, double u_max, int n_threads,
                std::vector<double> &u_edges, std::vector<cd> &vals) {
    ConeSheet sh(k_p, k_m, d, zf, beta, a, zs, p);
    sh.cover(u_max, n_threads);
    sh.table(u_edges, vals);
}

std::string py_repr(double x) {
    if (std::isnan(x)) return "nan";
    if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
    char buf[64];
    int prec = 1;
    for (; prec <= 17; prec++) {
        std::snprintf(buf, sizeof buf, "%.*e", prec - 1, x);
        if (std::strtod(buf, nullptr) == x) break;
    }
    // buf: d.ddde[+-]XX ; Python's repr: fixed for -4 <= exp < 16
    std::string s = buf;
    const size_t e = s.find('e');
    std::string mant = s.substr(0, e);
    const int exp = std::atoi(s.c_str() + e + 1);
    bool neg = false;
    if (!mant.empty() && mant[0] == '-') {
        neg = true;
        mant = mant.substr(1);
    }
    std::string digits;
    for (char c : mant)
        if (c != '.') digits += c;
    std::string out;
    if (exp >= -4 && exp < 16) {
        if (exp >= 0) {
            if (static_cast<int>(digits.size()) <= exp + 1) {
                out = digits + std::string(static_cast<size_t>(exp + 1 - static_cast<int>(digits.size())), '0') + ".0";
            } else {
                out = digits.substr(0, static_cast<size_t>(exp + 1)) + "." + digits.substr(static_cast<size_t>(exp + 1));
            }
        } else {
            out = "0." + std::string(static_cast<size_t>(-exp - 1), '0') + digits;
        }
    } else {
        out = digits.substr(0, 1);
        if (digits.size() > 1) out += "." + digits.substr(1);
        char eb[16];
        std::snprintf(eb, sizeof eb, "e%c%02d", exp < 0 ? '-' : '+', std::abs(exp));
        out += eb;
    }
    return neg ? "-" + out : out;
}

namespace {
// The default-on features (`Feature.default` in `momwire._features`):
// requested from the start, as Python's bspline and razor solvers have them
// on unless told otherwise, so every C++ route (an executable, a test's
// Python-free driver, an in-process seam) fills as those do by default.
// Python's sinusoidal and sinusoidal-Galerkin fills run every lever off
// (`_near_interface.under_levers`, momwire#1980); the nec42-sinusoidal
// executable, past the levers' reach, withdraws them. An executable
// withdraws one its environment turns off (`withdraw_feature`).
Features default_requested() {
    Features f;
    f.factored_columns = true;
    f.height_sheet_recal = true;
    // momwire#1898, on by default since 2026-11-28: read by
    // `bspline::solve_ports` alone, so the razor2p and sinusoidal routes
    // never see it; the executables past its reach (nec42-sinusoidal,
    // nec2c-sinusoidal) withdraw it with the levers
    f.kcl_nullspace = true;
    // momwire#1860 B1, on by default since 2026-12-08 (momwire#2298): read
    // by bspline's crossing fill alone (`_bspline_fill_core`), so razor2p's
    // and the sinusoidal routes never see it
    f.crossing_above_rule = true;
    // The crossing table, on by default since 2026-12-09 (Steve,
    // momwire#1173) under its size scope (`crossing_cheb_in_scope`): read by
    // the two crossing fills, razor2p's and bs2's; the executables past its
    // reach (nec42-bs2 and deeper) withdraw it
    f.crossing_cheb = true;
    return f;
}

Features g_requested = default_requested(), g_active, g_stamped;
bool g_stamp_uncertified = false;  // `requested_stamp`'s tail (momwire#1911)

bool *feature_slot(Features &f, const std::string &name) {
    if (name == "point_cplx_staged") return &f.point_cplx_staged;
    if (name == "factored_columns") return &f.factored_columns;
    if (name == "height_sheet_recal") return &f.height_sheet_recal;
    if (name == "crossing_table") return &f.crossing_table;
    if (name == "crossing_above_rule") return &f.crossing_above_rule;
    if (name == "crossing_sheet_retune") return &f.crossing_sheet_retune;
    if (name == "kcl_nullspace") return &f.kcl_nullspace;
    if (name == "exact_kernel_series") return &f.exact_kernel_series;
    if (name == "crossing_anchors") return &f.crossing_anchors;
    if (name == "crossing_cheb") return &f.crossing_cheb;
    if (name == "transmitted_anchors") return &f.transmitted_anchors;
    if (name == "pair_reuse") return &f.pair_reuse;
    return nullptr;
}
}  // namespace

Features &requested_features() { return g_requested; }
// `ActiveFeatures`' set, this thread's alone; null outside one.
thread_local const Features *t_active = nullptr;

const Features &active_features() { return t_active != nullptr ? *t_active : g_active; }

bool request_feature(const std::string &name, bool stamped) {
    bool *slot = feature_slot(g_requested, name);
    if (slot == nullptr) return false;
    *slot = true;
    if (stamped) *feature_slot(g_stamped, name) = true;
    return true;
}

bool withdraw_feature(const std::string &name) {
    bool *slot = feature_slot(g_requested, name);
    if (slot == nullptr) return false;
    *slot = false;
    *feature_slot(g_stamped, name) = false;
    return true;
}

std::string requested_stamp() {
    const Features &f = g_stamped;
    std::string s;
    if (f.pair_reuse) s += "+pair_reuse";
    if (f.transmitted_anchors) s += "+transmitted_anchors";
    if (f.point_cplx_staged) s += "+point_cplx_staged";
    if (f.factored_columns) s += "+factored_columns";
    if (f.height_sheet_recal) s += "+height_sheet_recal";
    if (f.crossing_table) s += "+crossing_table";
    if (f.crossing_above_rule) s += "+crossing_above_rule";
    if (f.crossing_sheet_retune) s += "+crossing_sheet_retune";
    if (f.kcl_nullspace) s += "+kcl_nullspace";
    if (f.exact_kernel_series) s += "+exact_kernel_series";
    if (f.crossing_anchors) s += "+crossing_anchors";
    if (f.crossing_cheb) s += "+crossing_cheb";
    if (!s.empty() && g_stamp_uncertified) s += " uncertified on this platform";
    return s;
}

void stamp_uncertified(bool on) { g_stamp_uncertified = on; }

void reset_requested() {
    g_requested = default_requested();
    g_stamped = Features{};
    g_stamp_uncertified = false;
}

FeatureFill::FeatureFill() : saved_(g_active), saved_taken_(g_crossing_taken) {
    g_active = g_requested;
    g_crossing_taken = false;  // one fill, one `_CrossingFill`
}

FeatureFill::~FeatureFill() {
    g_active = saved_;
    g_crossing_taken = saved_taken_;
}

namespace {
std::mutex g_request_scope_mu;  // FeatureRequest's: one scope at a time
}  // namespace

FeatureRequest::FeatureRequest(const std::vector<std::string> &names)
    : lock_(g_request_scope_mu), saved_(g_requested) {
    for (const std::string &n : names) {
        // "-name" withdraws a default-on feature for the scope, as an
        // executable's environment set off would (`withdraw_feature`)
        const bool off = !n.empty() && n[0] == '-';
        const std::string name = off ? n.substr(1) : n;
        if (!(off ? withdraw_feature(name) : request_feature(name, false))) {
            g_requested = saved_;
            throw std::invalid_argument("not a C++ feature: " + name);
        }
    }
}

FeatureRequest::~FeatureRequest() { g_requested = saved_; }

bool crossing_table_taken() { return g_crossing_taken; }

CrossingEndsFirst::CrossingEndsFirst(bool taken_before) : after_main_(g_crossing_taken) {
    g_crossing_taken = taken_before;
}

CrossingEndsFirst::~CrossingEndsFirst() { g_crossing_taken = g_crossing_taken || after_main_; }

ActiveFeatures::ActiveFeatures(const Features &f) : mine_(f), saved_(t_active) { t_active = &mine_; }

ActiveFeatures::~ActiveFeatures() { t_active = saved_; }

struct SheetScope::Held {
    std::vector<decltype(g_sheets)::key_type> sheets;
    std::vector<ConeKey> cones;
};

SheetScope::SheetScope() : held_(new Held) {
    std::lock_guard<std::mutex> lock(g_sheet_mutex);
    for (const auto &kv : g_sheets) held_->sheets.push_back(kv.first);
    for (const auto &kv : g_cones) held_->cones.push_back(kv.first);
}

SheetScope::~SheetScope() {
    std::lock_guard<std::mutex> lock(g_sheet_mutex);
    for (auto it = g_sheets.begin(); it != g_sheets.end();) {
        if (std::find(held_->sheets.begin(), held_->sheets.end(), it->first) == held_->sheets.end())
            it = g_sheets.erase(it);
        else
            ++it;
    }
    for (auto it = g_cones.begin(); it != g_cones.end();) {
        if (std::find(held_->cones.begin(), held_->cones.end(), it->first) == held_->cones.end())
            it = g_cones.erase(it);
        else
            ++it;
    }
}

Memo::Memo() : cache(new ni_core::ColumnCache(16u << 20)) {}

uint64_t TripleIndex::mix(uint64_t a, uint64_t b, uint64_t c) {
    uint64_t h = a * 0x9E3779B97F4A7C15ULL;
    h ^= b + 0x7F4A7C159E3779B9ULL + (h << 6) + (h >> 2);
    h ^= c + 0x94D049BB133111EBULL + (h << 6) + (h >> 2);
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    return h;
}

void TripleIndex::rehash(size_t want) {
    size_t cap = 1024;
    while (cap < want) cap <<= 1;
    std::vector<Slot> old;
    old.swap(slots_);
    slots_.assign(cap, Slot{0, NONE});
    mask_ = cap - 1;
    for (const Slot &s : old) {
        if (s.v == NONE) continue;
        const Key &k = keys_[s.v];
        size_t p = static_cast<size_t>(mix(k.a, k.b, k.c)) & mask_;
        while (slots_[p].v != NONE) p = (p + 1) & mask_;
        slots_[p] = s;
    }
}

uint32_t TripleIndex::find(const double *row) const {
    const uint64_t a = bits(row[0] + 0.0), b = bits(row[1] + 0.0), c = bits(row[2] + 0.0);
    const uint64_t h = mix(a, b, c);
    const uint32_t tag = static_cast<uint32_t>(h >> 32);
    for (size_t p = static_cast<size_t>(h) & mask_;; p = (p + 1) & mask_) {
        const Slot &s = slots_[p];
        if (s.v == NONE) return NONE;
        if (s.tag == tag) {
            const Key &k = keys_[s.v];
            if (k.a == a && k.b == b && k.c == c) return s.v;
        }
    }
}

uint32_t TripleIndex::find_or_insert(const double *row, uint32_t v, bool &inserted) {
    if (2 * (n_ + 1) > slots_.size()) rehash(2 * slots_.size());
    const uint64_t a = bits(row[0] + 0.0), b = bits(row[1] + 0.0), c = bits(row[2] + 0.0);
    const uint64_t h = mix(a, b, c);
    const uint32_t tag = static_cast<uint32_t>(h >> 32);
    for (size_t p = static_cast<size_t>(h) & mask_;; p = (p + 1) & mask_) {
        Slot &s = slots_[p];
        if (s.v == NONE) {
            s = Slot{tag, v};
            if (keys_.size() <= v) keys_.resize(static_cast<size_t>(v) + 1, Key{0, 0, 0});
            keys_[v] = Key{a, b, c};
            n_++;
            inserted = true;
            return v;
        }
        if (s.tag == tag) {
            const Key &k = keys_[s.v];
            if (k.a == a && k.b == b && k.c == c) {
                inserted = false;
                return s.v;
            }
        }
    }
}

uint32_t Memo::find(const double *row) const {
    if (std::isnan(row[0]) || std::isnan(row[1]) || std::isnan(row[2])) return TripleIndex::NONE;
    return idx_.find(row);
}

bool Memo::lookup(const double *row, Six &out) const {
    const uint32_t i = find(row);
    if (i == TripleIndex::NONE) return false;
    out = vals_[i];
    return true;
}

void Memo::insert(const double *row, const Six &v) {
    bool ins = false;
    idx_.find_or_insert(row, static_cast<uint32_t>(vals_.size()), ins);
    if (ins) vals_.push_back(v);
}

void evaluate_fresh(const Evaluator &ev, const double *rows, size_t m, const int64_t *labels,
                    const SheetPlan *plan, ni_core::ColumnCache *cache, Six *out, FreshStats *stats) {
    if (m == 0) return;
    FreshStats own;
    FreshStats &st = stats != nullptr ? *stats : own;
    // `_sheet_take`: planes, then cones (`_cone_take`), then heights
    std::vector<char> take(m, 0), on_plane(m, 0);
    std::vector<int> cone(m, -1);
    bool any = false, any_cone = false;
    if (plan != nullptr && plan->any()) {
        for (size_t i = 0; i < m; i++) {
            const double rho = rows[3 * i], z = rows[3 * i + 1], zp = rows[3 * i + 2];
            const bool ok = rho >= 0.0 && std::isfinite(rho) && std::isfinite(z) && std::isfinite(zp);
            const bool onp = ok && z >= 0.0 &&
                             std::binary_search(plan->planes.begin(), plan->planes.end(), zp);
            on_plane[i] = onp;
            take[i] = onp;
        }
        if (!plan->cones.empty() && use_cone()) {
            const double a = plan->fold;
            for (size_t i = 0; i < m; i++) {
                if (on_plane[i]) continue;
                const double rho = rows[3 * i], z = rows[3 * i + 1], zp = rows[3 * i + 2];
                const bool ok = rho >= 0.0 && std::isfinite(rho) && std::isfinite(z) && std::isfinite(zp);
                if (!(ok && z >= 0.0 && zp < 0.0 && rho > a)) continue;
                const double u = cone_u(rho, a);
                if (!(u > 0.0)) continue;
                for (size_t k = 0; k < plan->cones.size(); k++) {
                    const Cone &c = plan->cones[k];
                    if (!std::binary_search(c.zs.begin(), c.zs.end(), z) || (u < c.d && z < c.d)) continue;
                    const double sl = (zp - c.zf) / u;
                    const double mg = CONE_MARGIN * std::fabs(c.blo);
                    if (sl >= c.blo - mg && sl <= c.bhi + mg) {
                        cone[i] = static_cast<int>(k);
                        take[i] = 1;
                        any_cone = true;
                        break;
                    }
                }
            }
        }
        for (size_t h = 0; h < plan->heights.size(); h++)
            for (size_t i = 0; i < m; i++) {
                const double rho = rows[3 * i], z = rows[3 * i + 1], zp = rows[3 * i + 2];
                const bool ok = rho >= 0.0 && std::isfinite(rho) && std::isfinite(z) && std::isfinite(zp);
                if (on_height(*plan, h, z) && ok && zp <= 0.0 && zp >= -plan->depths[h] && !on_plane[i] &&
                    cone[i] < 0)
                    take[i] = 1;
            }
        for (size_t i = 0; i < m; i++) any |= take[i] != 0;
    }
    if (!any) {
        column_twin(ev, rows, m, labels, cache, out);
        st.exact_rows += static_cast<int64_t>(m);
        return;
    }
    // `_evaluate_with_sheets`: the rest through the twin, alone.
    std::vector<double> rest;
    std::vector<int64_t> rest_lab;
    std::vector<size_t> rest_i;
    for (size_t i = 0; i < m; i++)
        if (!take[i]) {
            rest_i.push_back(i);
            rest.insert(rest.end(), rows + 3 * i, rows + 3 * i + 3);
            if (labels) rest_lab.push_back(labels[i]);
        }
    if (!rest_i.empty()) {
        std::vector<Six> got(rest_i.size());
        column_twin(ev, rest.data(), rest_i.size(), labels ? rest_lab.data() : nullptr, cache, got.data());
        for (size_t j = 0; j < rest_i.size(); j++) out[rest_i[j]] = got[j];
    }
    st.exact_rows += static_cast<int64_t>(rest_i.size());
    st.sheet_rows += static_cast<int64_t>(m - rest_i.size());
    // `_serve_from_sheets`: planes, then heights, each grown to this call's
    // farthest row on it.
    std::lock_guard<std::mutex> lock(g_sheet_mutex);
    for (int pass = 0; pass < 2; pass++) {
        const bool height = pass == 1;
        const std::vector<double> &values = height ? plan->heights : plan->planes;
        for (size_t k = 0; k < values.size(); k++) {
            const double v = values[k];
            std::vector<std::ptrdiff_t> idx;
            double rho_max = -std::numeric_limits<double>::infinity();
            double ext = height ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < m; i++) {
                const double col = rows[3 * i + (height ? 1 : 2)];
                bool sel = height ? on_height(*plan, k, col) : col == v;
                if (height)
                    sel = sel && take[i] && !on_plane[i] && cone[i] < 0;
                else
                    sel = sel && on_plane[i];
                if (!sel) continue;
                idx.push_back(static_cast<std::ptrdiff_t>(i));
                rho_max = std::max(rho_max, rows[3 * i]);
                if (height)
                    ext = std::min(ext, rows[3 * i + 2]);
                else
                    ext = std::max(ext, rows[3 * i + 1]);
            }
            if (idx.empty()) continue;
            st.sheet_planes++;
            if (height) st.height_rows += static_cast<int64_t>(idx.size());
            const double depth = height ? plan->depths[k] : -1.0;
            const double s_max = height ? v - ext : ext - v;
            PlaneSheet &sh = plane_sheet(ev.k_p, ev.k_m, v, height, depth);
            sh.cover(rho_max, s_max, ev.n_threads);
            store_sheet(sh);
            static_assert(sizeof(Six) == N_KEYS * sizeof(cd), "Six is N_KEYS contiguous complexes");
            if (height && !plan->lo.empty() && plan->lo[k] != plan->hi[k]) {
                // momwire#1860 L2: a snapped window's rows are read AT its
                // height
                std::vector<double> at(rows, rows + 3 * m);
                for (std::ptrdiff_t i : idx) at[3 * static_cast<size_t>(i) + 1] = v;
                sh.interpolate(at.data(), static_cast<std::ptrdiff_t>(m), idx, reinterpret_cast<cd *>(out),
                               ev.n_threads);
            } else {
                sh.interpolate(rows, static_cast<std::ptrdiff_t>(m), idx, reinterpret_cast<cd *>(out), ev.n_threads);
            }
        }
    }
    // `_serve_from_cones`: the full surface at beta_lo, plus the row's linear
    // step in slope from the coarse pair on a fan.
    if (any_cone) {
        const double a = plan->fold;
        for (size_t k = 0; k < plan->cones.size(); k++) {
            const Cone &c = plan->cones[k];
            std::vector<size_t> idx;
            std::vector<double> u;
            std::vector<int64_t> zi;
            double u_max = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < m; i++) {
                if (cone[i] != static_cast<int>(k)) continue;
                const double uu = cone_u(rows[3 * i], a);
                idx.push_back(i);
                u.push_back(uu);
                zi.push_back(std::lower_bound(c.zs.begin(), c.zs.end(), rows[3 * i + 1]) - c.zs.begin());
                u_max = std::max(u_max, uu);
            }
            if (idx.empty()) continue;
            st.sheet_planes++;
            st.cone_rows += static_cast<int64_t>(idx.size());
            std::vector<cd> vlo;
            ConeSheet &lo = cone_sheet(ev.k_p, ev.k_m, c, c.blo, a, CONE_P);
            lo.cover(u_max, ev.n_threads);
            lo.interpolate(u, zi, vlo, ev.n_threads);
            if (c.bhi != c.blo) {
                std::vector<cd> vclo, vchi;
                ConeSheet &clo = cone_sheet(ev.k_p, ev.k_m, c, c.blo, a, c.p_fan);
                clo.cover(u_max, ev.n_threads);
                clo.interpolate(u, zi, vclo, ev.n_threads);
                ConeSheet &chi = cone_sheet(ev.k_p, ev.k_m, c, c.bhi, a, c.p_fan);
                chi.cover(u_max, ev.n_threads);
                chi.interpolate(u, zi, vchi, ev.n_threads);
                for (size_t r = 0; r < idx.size(); r++) {
                    const double t = ((rows[3 * idx[r] + 2] - c.zf) / u[r] - c.blo) / (c.bhi - c.blo);
                    for (int q = 0; q < N_KEYS; q++) {
                        const size_t j = r * N_KEYS + static_cast<size_t>(q);
                        vlo[j] = cd(vlo[j].real() + t * (vchi[j].real() - vclo[j].real()),
                                    vlo[j].imag() + t * (vchi[j].imag() - vclo[j].imag()));
                    }
                }
            }
            for (size_t r = 0; r < idx.size(); r++)
                for (int q = 0; q < N_KEYS; q++) out[idx[r]][static_cast<size_t>(q)] = vlo[r * N_KEYS + static_cast<size_t>(q)];
        }
    }
}

// `_point_columns_exact`: one column per distinct rho (np.unique: ascending),
// its members in their order (a stable argsort of the inverse), through the
// point twin.
static void point_columns_exact(const Evaluator &ev, const double *rows, const std::vector<size_t> &sel,
                                cd *out) {
    const size_t m = sel.size();
    if (m == 0) return;
    std::vector<size_t> order(m);
    for (size_t j = 0; j < m; j++) order[j] = j;
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return rows[3 * sel[a]] < rows[3 * sel[b]]; });
    std::vector<double> uniq, zs(m), zps(m);
    std::vector<std::ptrdiff_t> offsets(1, 0);
    for (size_t j = 0; j < m; j++) {
        const double r = rows[3 * sel[order[j]]];
        if (uniq.empty() || r != uniq.back()) {
            if (!uniq.empty()) offsets.push_back(static_cast<std::ptrdiff_t>(j));
            uniq.push_back(r);
        }
        zs[j] = rows[3 * sel[order[j]] + 1];
        zps[j] = rows[3 * sel[order[j]] + 2];
    }
    offsets.push_back(static_cast<std::ptrdiff_t>(m));
    // `_refuse_bad_members`, in the walk's words.
    for (size_t j = 0; j < m; j++)
        if (zs[j] < 0.0 || zps[j] > 0.0)
            throw std::invalid_argument("need z >= 0 >= zp, got (" + py_repr(zs[j]) + ", " + py_repr(zps[j]) +
                                        ")");
    for (size_t c = 0; c + 1 < offsets.size(); c++)
        for (std::ptrdiff_t j = offsets[c]; j < offsets[c + 1]; j++) {
            const double sv = zs[static_cast<size_t>(j)] - zps[static_cast<size_t>(j)];
            if (uniq[c] < 0.0 || sv + uniq[c] <= 0.0)
                throw std::invalid_argument("need R > 0, got rho=" + py_repr(uniq[c]) + ", s=" + py_repr(sv));
        }
    std::vector<cd> vals(m * ni_point::N_POINT_KEYS);
    ni_point::point_columns(ev.k_p, ev.k_m, uniq.data(), offsets.data(),
                            static_cast<std::ptrdiff_t>(uniq.size()), zs.data(), zps.data(),
                            static_cast<std::ptrdiff_t>(m), LAM_MULT, COLUMN_P, DETOUR, ev.n_threads,
                            gx24().data(), gw24().data(), 24, vals.data());
    for (size_t j = 0; j < m; j++)
        for (int q = 0; q < ni_point::N_POINT_KEYS; q++)
            out[sel[order[j]] * ni_point::N_POINT_KEYS + static_cast<size_t>(q)] =
                vals[j * ni_point::N_POINT_KEYS + static_cast<size_t>(q)];
}

void point_tables(const Evaluator &ev, const SheetPlan *plan, const double *rows, size_t m, cd *out) {
    if (m == 0) return;
    // `_sheet_take(sub, plan, cones=False)`: planes, then heights.
    std::vector<char> take(m, 0), on_plane(m, 0);
    bool any = false;
    if (plan != nullptr && plan->any()) {
        for (size_t i = 0; i < m; i++) {
            const double rho = rows[3 * i], z = rows[3 * i + 1], zp = rows[3 * i + 2];
            const bool ok = rho >= 0.0 && std::isfinite(rho) && std::isfinite(z) && std::isfinite(zp);
            const bool onp =
                ok && z >= 0.0 && std::binary_search(plan->planes.begin(), plan->planes.end(), zp);
            on_plane[i] = onp;
            take[i] = onp;
        }
        for (size_t h = 0; h < plan->heights.size(); h++)
            for (size_t i = 0; i < m; i++) {
                const double rho = rows[3 * i], z = rows[3 * i + 1], zp = rows[3 * i + 2];
                const bool ok = rho >= 0.0 && std::isfinite(rho) && std::isfinite(z) && std::isfinite(zp);
                if (on_height(*plan, h, z) && ok && zp <= 0.0 && zp >= -plan->depths[h] && !on_plane[i])
                    take[i] = 1;
            }
        for (size_t i = 0; i < m; i++) any |= take[i] != 0;
    }
    std::vector<size_t> rest;
    for (size_t i = 0; i < m; i++)
        if (!take[i]) rest.push_back(i);
    point_columns_exact(ev, rows, rest, out);
    if (!any) return;
    // `_serve_from_sheets(..., "point")`: planes, then heights, each grown to
    // this call's farthest row on it.
    std::lock_guard<std::mutex> lock(g_sheet_mutex);
    for (int pass = 0; pass < 2; pass++) {
        const bool height = pass == 1;
        const std::vector<double> &values = height ? plan->heights : plan->planes;
        for (size_t k = 0; k < values.size(); k++) {
            const double v = values[k];
            std::vector<std::ptrdiff_t> idx;
            double rho_max = -std::numeric_limits<double>::infinity();
            double ext = height ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < m; i++) {
                const double col = rows[3 * i + (height ? 1 : 2)];
                bool sel = height ? on_height(*plan, k, col) : col == v;
                sel = height ? (sel && take[i] && !on_plane[i]) : (sel && on_plane[i]);
                if (!sel) continue;
                idx.push_back(static_cast<std::ptrdiff_t>(i));
                rho_max = std::max(rho_max, rows[3 * i]);
                if (height)
                    ext = std::min(ext, rows[3 * i + 2]);
                else
                    ext = std::max(ext, rows[3 * i + 1]);
            }
            if (idx.empty()) continue;
            const double depth = height ? plan->depths[k] : -1.0;
            const double s_max = height ? v - ext : ext - v;
            PlaneSheet &sh = plane_sheet(ev.k_p, ev.k_m, v, height, depth, true);
            sh.cover(rho_max, s_max, ev.n_threads);
            store_sheet(sh);
            if (height && !plan->lo.empty() && plan->lo[k] != plan->hi[k]) {
                // momwire#1860 L2: a snapped window's rows are read AT its
                // height
                std::vector<double> at(rows, rows + 3 * m);
                for (std::ptrdiff_t i : idx) at[3 * static_cast<size_t>(i) + 1] = v;
                sh.interpolate(at.data(), static_cast<std::ptrdiff_t>(m), idx, out, ev.n_threads);
            } else {
                sh.interpolate(rows, static_cast<std::ptrdiff_t>(m), idx, out, ev.n_threads);
            }
        }
    }
}

void designed_index(const Evaluator &ev, Memo &memo, const double *rho, const double *z,
                    const double *zp, size_t n, const int64_t *labels, uint32_t *idx,
                    int n_threads, std::vector<double> *fresh) {
    // The memo's hits first (read-only, so any split). A row's hit or miss
    // depends on its triple alone, so the misses' first appearances are the
    // order `_unique_rows` then the memo filter would give the fresh rows.
    const std::ptrdiff_t nn = static_cast<std::ptrdiff_t>(n);
    const bool memo_empty = memo.size() == 0;
#if defined(_OPENMP)
    int nt = omp_get_max_threads();
    if (n_threads > 0) nt = std::min(nt, n_threads);
    if (n < 16384) nt = 1;
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
#else
    (void)n_threads;
#endif
    for (std::ptrdiff_t i = 0; i < nn; i++) {
        const double row[3] = {rho[i], z[i], zp[i]};
        idx[i] = memo_empty ? TripleIndex::NONE : memo.find(row);
    }
    size_t n_miss = 0;
    for (size_t i = 0; i < n; i++) n_miss += idx[i] == TripleIndex::NONE;
    if (n_miss == 0) return;
    // The misses, each distinct triple claimed in the memo at its value's
    // future index (base + its place among the fresh rows); nothing reads
    // the memo before the values land. A NaN row never hits the memo, so
    // NaN triples are deduplicated apart (their key bits alike).
    const uint32_t base = static_cast<uint32_t>(memo.size());
    TripleIndex &keys = memo.keys();
    TripleIndex nan_rows;
    std::vector<double> rows;
    std::vector<int64_t> lab;
    auto claim = [&](size_t i) {
        const double row[3] = {rho[i], z[i], zp[i]};
        const uint32_t next = base + static_cast<uint32_t>(rows.size() / 3);
        bool ins = false;
        const bool nan = std::isnan(row[0]) || std::isnan(row[1]) || std::isnan(row[2]);
        const uint32_t v = nan ? nan_rows.find_or_insert(row, next, ins) : keys.find_or_insert(row, next, ins);
        if (ins) {
            rows.insert(rows.end(), row, row + 3);
            if (labels) lab.push_back(labels[i]);
        }
        return v;
    };
#if defined(_OPENMP)
    if (nt > 1) {
        // Each chunk's misses deduplicated on their own (any thread), then
        // the chunks' distinct triples claimed in chunk order, each at its
        // first appearance within the chunk: the claim order is the serial
        // walk's (first appearance over the whole call), with one claim per
        // chunk-distinct triple instead of one per point.
        std::vector<uint32_t> loc(n, TripleIndex::NONE);
        std::vector<std::vector<size_t>> first(static_cast<size_t>(nt));
        std::vector<std::vector<uint32_t>> to(static_cast<size_t>(nt));
        #pragma omp parallel for schedule(static, 1) num_threads(nt)
        for (int c = 0; c < nt; c++) {
            const size_t i0 = n * static_cast<size_t>(c) / static_cast<size_t>(nt);
            const size_t i1 = n * static_cast<size_t>(c + 1) / static_cast<size_t>(nt);
            TripleIndex li;
            li.reserve((i1 - i0) / 8);
            std::vector<size_t> &fc = first[static_cast<size_t>(c)];
            for (size_t i = i0; i < i1; i++) {
                if (idx[i] != TripleIndex::NONE) continue;
                const double row[3] = {rho[i], z[i], zp[i]};
                bool ins = false;
                loc[i] = li.find_or_insert(row, static_cast<uint32_t>(fc.size()), ins);
                if (ins) fc.push_back(i);
            }
        }
        size_t n_first = 0;
        for (const auto &fc : first) n_first += fc.size();
        keys.reserve(keys.size() + n_first);
        rows.reserve(3 * n_first);
        if (labels) lab.reserve(n_first);
        for (int c = 0; c < nt; c++) {
            const std::vector<size_t> &fc = first[static_cast<size_t>(c)];
            std::vector<uint32_t> &tc = to[static_cast<size_t>(c)];
            tc.resize(fc.size());
            for (size_t u = 0; u < fc.size(); u++) tc[u] = claim(fc[u]);
        }
        #pragma omp parallel for schedule(static, 1) num_threads(nt)
        for (int c = 0; c < nt; c++) {
            const size_t i0 = n * static_cast<size_t>(c) / static_cast<size_t>(nt);
            const size_t i1 = n * static_cast<size_t>(c + 1) / static_cast<size_t>(nt);
            const std::vector<uint32_t> &tc = to[static_cast<size_t>(c)];
            for (size_t i = i0; i < i1; i++)
                if (loc[i] != TripleIndex::NONE) idx[i] = tc[loc[i]];
        }
    } else
#endif
    {
        for (size_t i = 0; i < n; i++)
            if (idx[i] == TripleIndex::NONE) idx[i] = claim(i);
    }
    const size_t m = rows.size() / 3;
    if (m == 0) return;
    if (fresh != nullptr) fresh->insert(fresh->end(), rows.begin(), rows.end());
    std::vector<Six> vals(m);
    if (memo.cheb != nullptr)
        memo.cheb->serve(rows.data(), m, vals.data());
    else
        evaluate_fresh(ev, rows.data(), m, labels ? lab.data() : nullptr,
                       memo.have_plan ? &memo.plan : nullptr, memo.cache.get(), vals.data());
    memo.append_values(vals.data(), m);
}

void unique_rows(const double *rho, const double *z, const double *zp, size_t n, const int64_t *labels,
                 std::vector<double> &rows, std::vector<int64_t> &lab, uint32_t *inverse) {
    TripleIndex seen;
    seen.reserve(n);
    for (size_t i = 0; i < n; i++) {
        const double row[3] = {rho[i], z[i], zp[i]};
        bool ins = false;
        inverse[i] = seen.find_or_insert(row, static_cast<uint32_t>(rows.size() / 3), ins);
        if (ins) {
            rows.insert(rows.end(), row, row + 3);
            if (labels) lab.push_back(labels[i]);
        }
    }
}

void designed_tables(const Evaluator &ev, Memo *memo, const double *rho, const double *z,
                     const double *zp, size_t n, const int64_t *labels, Six *out) {
    if (memo != nullptr) {
        std::vector<uint32_t> idx(n);
        designed_index(ev, *memo, rho, z, zp, n, labels, idx.data(), 1);
        for (size_t i = 0; i < n; i++) out[i] = memo->at(idx[i]);
        return;
    }
    std::vector<double> rows;
    std::vector<int64_t> lab;
    std::vector<uint32_t> inverse(n);
    unique_rows(rho, z, zp, n, labels, rows, lab, inverse.data());
    const size_t m = rows.size() / 3;
    std::vector<Six> block(m);
    evaluate_fresh(ev, rows.data(), m, labels ? lab.data() : nullptr, nullptr, nullptr, block.data());
    for (size_t i = 0; i < n; i++) out[i] = block[inverse[i]];
}

// --------------------------------------------------------------------------
// The sheet plan (`sheet_plan`, `_census`).

namespace {

// `_xy_groups`: the distinct exact (x, y) (sorted lexicographically, as
// np.unique(axis=0)) and each node's group.
void xy_groups(const std::vector<double> &x, const std::vector<double> &y, std::vector<double> &gx,
               std::vector<double> &gy, std::vector<int64_t> &inv) {
    std::map<std::pair<double, double>, int64_t> ids;
    for (size_t i = 0; i < x.size(); i++) ids.emplace(std::make_pair(x[i] + 0.0, y[i] + 0.0), 0);
    int64_t g = 0;
    gx.clear();
    gy.clear();
    for (auto &kv : ids) {
        kv.second = g++;
        gx.push_back(kv.first.first);
        gy.push_back(kv.first.second);
    }
    inv.resize(x.size());
    for (size_t i = 0; i < x.size(); i++) inv[i] = ids[std::make_pair(x[i] + 0.0, y[i] + 0.0)];
}

struct Grouped {
    std::vector<double> gx, gy;
    std::vector<std::vector<double>> vals;  // per group, distinct coord ascending
    std::vector<double> lo, hi;
};

// `_grouped(nodes, 2)`.
Grouped grouped(const std::vector<double> &nodes) {
    const size_t n = nodes.size() / 3;
    std::vector<double> x(n), y(n);
    for (size_t i = 0; i < n; i++) {
        x[i] = nodes[3 * i];
        y[i] = nodes[3 * i + 1];
    }
    Grouped g;
    std::vector<int64_t> inv;
    xy_groups(x, y, g.gx, g.gy, inv);
    std::vector<std::set<double>> sets(g.gx.size());
    for (size_t i = 0; i < n; i++) sets[static_cast<size_t>(inv[i])].insert(nodes[3 * i + 2] + 0.0);
    for (auto &s : sets) {
        g.vals.emplace_back(s.begin(), s.end());
        g.lo.push_back(*s.begin());
        g.hi.push_back(*s.rbegin());
    }
    return g;
}

// `_rho_matrix(gxy, hxy, a)`: hypot(hypot(gx - hx, gy - hy), a), (G, H).
std::vector<double> rho_matrix(const std::vector<double> &gx, const std::vector<double> &gy, size_t g_rows,
                               const std::vector<double> &hx, const std::vector<double> &hy, double a) {
    std::vector<double> out(g_rows * hx.size());
    for (size_t g = 0; g < g_rows; g++)
        for (size_t h = 0; h < hx.size(); h++)
            out[g * hx.size() + h] = std::hypot(std::hypot(gx[g] - hx[h], gy[g] - hy[h]), a);
    return out;
}

size_t n_unique(std::vector<double> v) {
    for (double &x : v) x += 0.0;
    std::sort(v.begin(), v.end());
    return static_cast<size_t>(std::unique(v.begin(), v.end()) - v.begin());
}

struct Part {
    std::vector<double> r;  // (G, H) row-major
    size_t G = 0, H = 0;
    std::vector<std::vector<double>> zg;
    std::vector<double> sep;  // per group
    std::vector<char> credit;  // per H
};

// `_distinct_pairs(parts)`.
size_t distinct_pairs(const std::vector<Part> &parts) {
    std::vector<std::vector<double>> rows_of;
    std::vector<size_t> count_of;
    std::map<double, std::vector<size_t>> by_z;
    for (const Part &p : parts) {
        for (size_t g = 0; g < p.G; g++) {
            std::vector<double> rs(p.r.begin() + static_cast<std::ptrdiff_t>(g * p.H),
                                   p.r.begin() + static_cast<std::ptrdiff_t>((g + 1) * p.H));
            std::sort(rs.begin(), rs.end());
            size_t cnt = 1;
            for (size_t j = 1; j < rs.size(); j++) cnt += rs[j] != rs[j - 1];
            const size_t gid = rows_of.size();
            rows_of.push_back(rs);
            count_of.push_back(cnt);
            for (double zv : p.zg[g]) by_z[zv + 0.0].push_back(gid);
        }
    }
    size_t n = 0;
    std::map<std::vector<size_t>, size_t> uni;
    for (auto &kv : by_z) {
        const std::vector<size_t> &gids = kv.second;
        if (gids.size() == 1) {
            n += count_of[gids[0]];
            continue;
        }
        auto it = uni.find(gids);
        if (it == uni.end()) {
            std::vector<double> all;
            for (size_t g : gids) all.insert(all.end(), rows_of[g].begin(), rows_of[g].end());
            it = uni.emplace(gids, n_unique(all)).first;
        }
        n += it->second;
    }
    return n;
}

// `_plane_pays(k_p, k_m, d, parts, depth, lone_worth)` (lone_worth < 0:
// None).
bool plane_pays(double k_p, cd k_m, double d, const std::vector<Part> &parts, double depth,
                double lone_worth = -1.0) {
    double rho_max = -std::numeric_limits<double>::infinity(), s_max = rho_max;
    for (const Part &p : parts) {
        for (double v : p.r) rho_max = std::max(rho_max, v);
        for (double v : p.sep) s_max = std::max(s_max, v);
    }
    const double nodes = sheet_nodes_to(k_p, k_m, d, rho_max, s_max, depth);
    const double need = nodes * (depth < 0 ? sheet_build_weight() : sheet_height_weight());
    const double w = SHEET_ROW_WORTH;
    if (lone_worth >= 0.0) {
        // momwire#1860 L2: the upper bound first (every row distinct)
        double ub = 0.0;
        bool all_lone = true;
        for (const Part &p : parts) {
            size_t n_z = 0;
            for (const auto &z : p.zg) n_z += z.size();
            size_t n_c = 0;
            for (char c : p.credit) n_c += c ? 1 : 0;
            all_lone = all_lone && n_c == p.H;
            ub += static_cast<double>(n_z) *
                  (static_cast<double>(n_c) * lone_worth + static_cast<double>(p.H - n_c) * w);
        }
        if (ub < need) return false;
        const size_t n_all = distinct_pairs(parts);
        size_t n_lone = 0;
        if (all_lone) {
            n_lone = n_all;
        } else {
            std::vector<Part> lone;
            for (const Part &p : parts) {
                std::vector<size_t> cols;
                for (size_t h = 0; h < p.H; h++)
                    if (p.credit[h]) cols.push_back(h);
                if (cols.empty()) continue;
                Part q;
                q.G = p.G;
                q.H = cols.size();
                q.r.resize(q.G * q.H);
                for (size_t g = 0; g < p.G; g++)
                    for (size_t c = 0; c < cols.size(); c++) q.r[g * q.H + c] = p.r[g * p.H + cols[c]];
                q.zg = p.zg;
                q.sep = p.sep;
                q.credit.assign(q.H, 1);
                lone.push_back(std::move(q));
            }
            n_lone = lone.empty() ? 0 : distinct_pairs(lone);
        }
        return static_cast<double>(n_lone) * lone_worth + static_cast<double>(n_all - n_lone) * w >= need;
    }
    double n_rows_ub = 0, n_rho_ub = 0;
    std::vector<std::vector<double>> credited;
    for (const Part &p : parts) {
        size_t zs = 0;
        for (const auto &z : p.zg) zs += z.size();
        n_rows_ub += static_cast<double>(p.H * zs);
        std::vector<double> c;
        for (size_t g = 0; g < p.G; g++)
            for (size_t h = 0; h < p.H; h++)
                if (p.credit[h]) c.push_back(p.r[g * p.H + h]);
        n_rho_ub += static_cast<double>(c.size());
        credited.push_back(std::move(c));
    }
    if (n_rho_ub + n_rows_ub * w < need) return false;
    const size_t cap = static_cast<size_t>(std::max(4096.0, 4 * need));
    std::vector<double> pre;
    size_t got = 0;
    for (const auto &c : credited) {
        const size_t take = std::min(c.size(), cap - got);
        pre.insert(pre.end(), c.begin(), c.begin() + static_cast<std::ptrdiff_t>(take));
        got += take;
        if (got >= cap) break;
    }
    if (static_cast<double>(n_unique(pre)) * (1.0 + w) >= need) return true;
    std::vector<double> all;
    for (const auto &c : credited) all.insert(all.end(), c.begin(), c.end());
    return static_cast<double>(n_unique(all)) + static_cast<double>(distinct_pairs(parts)) * w >= need;
}

struct Side {
    std::vector<double> above, below;  // (n, 3)
};

struct Fixed {
    const Grouped *g;
    std::vector<double> hx, hy;
    std::vector<char> credit;
};

// `_prefix_pays`.
bool prefix_pays(double k_p, cd k_m, double d, const std::vector<Fixed> &fixed, double rho_far,
                 double s_max, double a) {
    const double nodes = sheet_nodes_to(k_p, k_m, d, std::hypot(rho_far, a), s_max, -1);
    const double need = nodes * sheet_build_weight();
    const size_t cap = static_cast<size_t>(std::max(4096.0, 4 * need));
    std::vector<double> pre;
    size_t got = 0;
    for (const Fixed &f : fixed) {
        std::vector<double> hx, hy;
        for (size_t h = 0; h < f.hx.size(); h++)
            if (f.credit[h]) {
                hx.push_back(f.hx[h]);
                hy.push_back(f.hy[h]);
            }
        if (hx.empty()) continue;
        const size_t rows = std::min(f.g->gx.size(), (cap - got + hx.size() - 1) / hx.size());
        const std::vector<double> blk = rho_matrix(f.g->gx, f.g->gy, rows, hx, hy, a);
        pre.insert(pre.end(), blk.begin(), blk.end());
        got += blk.size();
        if (got >= cap) break;
    }
    return static_cast<double>(n_unique(pre)) * (1.0 + SHEET_ROW_WORTH) >= need;
}

// `_snap_heights(z)` (momwire#1860 L2): z with each run of values within
// SHEET_HEIGHT_SNAP_ULPS ulp of its neighbour mapped to the run's most
// frequent value (the least on a tie), and the runs as (rep, lo, hi),
// ascending.
void snap_heights(const std::vector<double> &z_in, std::vector<double> &snapped, std::vector<double> &rep,
                  std::vector<double> &lo, std::vector<double> &hi) {
    std::vector<double> z(z_in);
    for (double &v : z) v += 0.0;
    std::vector<double> vals(z);
    std::sort(vals.begin(), vals.end());
    vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
    snapped.assign(z.size(), 0.0);
    rep.clear();
    lo.clear();
    hi.clear();
    if (vals.empty()) return;
    std::vector<int64_t> cnt(vals.size(), 0);
    for (double v : z) cnt[static_cast<size_t>(std::lower_bound(vals.begin(), vals.end(), v) - vals.begin())]++;
    std::vector<size_t> run(vals.size(), 0);
    for (size_t i = 1; i < vals.size(); i++) {
        const double a = std::fabs(vals[i]);
        const double sp = std::nextafter(a, std::numeric_limits<double>::infinity()) - a;  // np.spacing
        const double tol = SHEET_HEIGHT_SNAP_ULPS * sp;
        run[i] = run[i - 1] + ((vals[i] - vals[i - 1]) > tol ? 1 : 0);
    }
    const size_t n_run = run.back() + 1;
    rep.assign(n_run, 0.0);
    lo.assign(n_run, 0.0);
    hi.assign(n_run, 0.0);
    std::vector<int64_t> best(n_run, -1);
    for (size_t i = 0; i < vals.size(); i++) {
        const size_t r = run[i];
        if (i == 0 || run[i - 1] != r) lo[r] = vals[i];
        hi[r] = vals[i];
        if (cnt[i] > best[r]) {  // ascending values: the least wins a tie
            best[r] = cnt[i];
            rep[r] = vals[i];
        }
    }
    for (size_t j = 0; j < z.size(); j++)
        snapped[j] = rep[run[static_cast<size_t>(std::lower_bound(vals.begin(), vals.end(), z[j]) - vals.begin())]];
}

// `_height_reach(deep)`.
double height_reach(double deep) {
    return std::pow(2.0, std::ceil(std::log2(std::max(deep, std::pow(2.0, -6.0)))));
}

struct Census {
    std::vector<double> planes;
    std::vector<std::pair<double, double>> heights;
};

// `_cancel.poll()` where the Python census polls (momwire#2289: the plan is
// made here for a Python fill, which a cancel must be able to stop).
void poll(uintptr_t cancel_flag) {
    if (cancel_flag != 0 && *reinterpret_cast<const volatile int32_t *>(cancel_flag) != 0) throw ni_core::Aborted{};
}

// `_census(sides, height, k_p, k_m, a, skip, recal)`; `st` counts the rows
// it guards and declines, as `_SHEET_STATS` does.
void census(const std::vector<Side> &sides, bool height, double k_p, cd k_m, double a,
            const std::vector<double> &skip, Census &out, bool recal, PlanStats &st, uintptr_t cancel_flag) {
    struct Per {
        Grouped g;
        std::vector<double> fx;  // (n, 3)
        std::vector<double> vals;
        std::vector<int64_t> inv;
        std::vector<char> big, lone;
    };
    std::vector<Per> per;
    std::map<double, std::array<double, 4>> cand;  // n_rows, n_rho, rho_lb, s_lb
    for (const Side &sd : sides) {
        poll(cancel_flag);
        std::vector<double> vary, fixed;
        if (height) {
            for (size_t i = 0; i < sd.below.size() / 3; i++)
                if (!std::binary_search(skip.begin(), skip.end(), sd.below[3 * i + 2]) &&
                    std::find(skip.begin(), skip.end(), sd.below[3 * i + 2]) == skip.end())
                    vary.insert(vary.end(), sd.below.begin() + 3 * i, sd.below.begin() + 3 * i + 3);
            fixed = sd.above;
        } else {
            vary = sd.above;
            fixed = sd.below;
        }
        std::vector<double> fx;
        for (size_t i = 0; i < fixed.size() / 3; i++)
            if (height ? fixed[3 * i + 2] > 0.0 : fixed[3 * i + 2] < 0.0)
                fx.insert(fx.end(), fixed.begin() + 3 * i, fixed.begin() + 3 * i + 3);
        const size_t n_vary = vary.size() / 3, nfx = fx.size() / 3;
        if (n_vary == 0 || nfx == 0) continue;
        Per P;
        // np.unique(fx z, return_inverse, return_counts)
        std::vector<double> zz(nfx);
        for (size_t i = 0; i < nfx; i++) zz[i] = fx[3 * i + 2];
        std::vector<double> vals(zz);
        std::sort(vals.begin(), vals.end());
        vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
        std::vector<int64_t> inv(nfx);
        std::vector<int64_t> cnt(vals.size(), 0);
        for (size_t i = 0; i < nfx; i++) {
            inv[i] = std::lower_bound(vals.begin(), vals.end(), zz[i]) - vals.begin();
            cnt[static_cast<size_t>(inv[i])]++;
        }
        std::vector<char> lone(nfx, 0);
        // momwire#1860 L2 (`recal`): a height's lone rows counted as a
        // plane's are
        if (!height || recal) {
            std::vector<double> x(nfx), y(nfx), fgx, fgy;
            for (size_t i = 0; i < nfx; i++) {
                x[i] = fx[3 * i];
                y[i] = fx[3 * i + 1];
            }
            std::vector<int64_t> finv;
            xy_groups(x, y, fgx, fgy, finv);
            std::set<std::pair<int64_t, int64_t>> pairs;
            for (size_t i = 0; i < nfx; i++) pairs.emplace(finv[i], inv[i]);
            std::vector<int64_t> per_group(fgx.size(), 0);
            for (const auto &pr : pairs) per_group[static_cast<size_t>(pr.first)]++;
            for (size_t i = 0; i < nfx; i++) lone[i] = per_group[static_cast<size_t>(finv[i])] == 1;
        }
        std::vector<double> n_lone(vals.size(), 0.0);
        for (size_t i = 0; i < nfx; i++) n_lone[static_cast<size_t>(inv[i])] += lone[i] ? 1.0 : 0.0;
        std::vector<char> big(vals.size(), 0);
        bool any_big = false;
        for (size_t v = 0; v < vals.size(); v++) {
            big[v] = static_cast<double>(cnt[v] * static_cast<int64_t>(n_vary)) >= SHEET_MIN_ROWS;
            any_big |= big[v] != 0;
        }
        if (!any_big) continue;
        P.g = grouped(vary);
        double zlo = std::numeric_limits<double>::infinity(), zhi = -zlo;
        for (double v : P.g.lo) zlo = std::min(zlo, v);
        for (double v : P.g.hi) zhi = std::max(zhi, v);
        std::vector<double> far(vals.size(), 0.0);
        for (size_t j = 0; j < nfx; j++) {
            if (!big[static_cast<size_t>(inv[j])]) continue;
            double dj = -std::numeric_limits<double>::infinity();
            for (size_t g = 0; g < P.g.gx.size(); g++)
                dj = std::max(dj, std::hypot(fx[3 * j] - P.g.gx[g], fx[3 * j + 1] - P.g.gy[g]));
            far[static_cast<size_t>(inv[j])] = std::max(far[static_cast<size_t>(inv[j])], dj);
        }
        for (size_t i = 0; i < vals.size(); i++) {
            if (!big[i]) continue;
            const double v = vals[i];
            const double sep = height ? v - zlo : zhi - v;
            auto it = cand.find(v);
            if (it == cand.end()) it = cand.emplace(v, std::array<double, 4>{0, 0, 0, 0}).first;
            it->second[0] += static_cast<double>(cnt[i] * static_cast<int64_t>(n_vary));
            it->second[1] += n_lone[i] * static_cast<double>(recal ? n_vary : P.g.gx.size());
            it->second[2] = std::max(it->second[2], far[i]);
            it->second[3] = std::max(it->second[3], sep);
        }
        P.fx = fx;
        P.vals = vals;
        P.inv = inv;
        P.big = big;
        P.lone = lone;
        per.push_back(std::move(P));
    }
    const double w = SHEET_ROW_WORTH;
    const double weight = height ? sheet_height_weight() : sheet_build_weight();
    const double per_cell = SHEET_P * SHEET_P;
    for (const auto &kv : cand) {
        const double v = kv.first;
        const double n_rows = kv.second[0], n_rho = kv.second[1], rho_lb = kv.second[2], s_lb = kv.second[3];
        poll(cancel_flag);
        if (std::fabs(v) < SHEET_MIN_DEPTH) {
            st.guarded_rows += static_cast<int64_t>(n_rows);
            continue;
        }
        const double d = std::fabs(v);
        const double n_r = 2 + std::max(0.0, std::ceil(std::log2(std::max(rho_lb, d) / d)));
        const double n_s = std::max(1.0, std::ceil(std::log2(std::max(s_lb, d) / d)));
        // momwire#1860 L2 (`recal`): n_rho is the lone fixed nodes' rows
        const double best = recal ? (n_rows - n_rho) * w + n_rho * SHEET_HEIGHT_LONE_WORTH
                                  : n_rows * w + (height ? 0.0 : n_rho);
        if (best < n_r * (height ? 1.0 : n_s) * per_cell * weight ||
            (!height && best < sheet_nodes_to(k_p, k_m, d, rho_lb, s_lb, -1) * weight)) {
            st.declined_rows += static_cast<int64_t>(n_rows);
            continue;
        }
        std::vector<Fixed> fixed;
        for (const Per &P : per) {
            const size_t i = static_cast<size_t>(std::lower_bound(P.vals.begin(), P.vals.end(), v) - P.vals.begin());
            if (i >= P.vals.size() || P.vals[i] != v || !P.big[i]) continue;
            std::vector<double> x, y;
            std::vector<char> lone_on;
            for (size_t j = 0; j < P.inv.size(); j++)
                if (static_cast<size_t>(P.inv[j]) == i) {
                    x.push_back(P.fx[3 * j]);
                    y.push_back(P.fx[3 * j + 1]);
                    lone_on.push_back(P.lone[j]);
                }
            Fixed f;
            f.g = &P.g;
            std::vector<int64_t> hinv;
            xy_groups(x, y, f.hx, f.hy, hinv);
            f.credit.assign(f.hx.size(), 1);
            for (size_t j = 0; j < hinv.size(); j++)
                f.credit[static_cast<size_t>(hinv[j])] = f.credit[static_cast<size_t>(hinv[j])] && lone_on[j];
            fixed.push_back(std::move(f));
        }
        if (!height && prefix_pays(k_p, k_m, d, fixed, rho_lb, s_lb, a)) {
            out.planes.push_back(v);
            continue;
        }
        std::vector<Part> parts;
        double deep = 0.0;
        for (const Fixed &f : fixed) {
            Part pt;
            pt.G = f.g->gx.size();
            pt.H = f.hx.size();
            pt.r = rho_matrix(f.g->gx, f.g->gy, pt.G, f.hx, f.hy, a);
            pt.zg = f.g->vals;
            pt.credit = f.credit;
            for (size_t g = 0; g < pt.G; g++) pt.sep.push_back(height ? v - f.g->lo[g] : f.g->hi[g] - v);
            if (height) {
                double mn = std::numeric_limits<double>::infinity();
                for (double l : f.g->lo) mn = std::min(mn, l);
                deep = std::max(deep, -mn);
            }
            parts.push_back(std::move(pt));
        }
        const double depth = height ? height_reach(deep) : -1.0;
        if (!plane_pays(k_p, k_m, d, parts, depth, recal ? SHEET_HEIGHT_LONE_WORTH : -1.0)) {
            st.declined_rows += static_cast<int64_t>(n_rows);
            continue;
        }
        if (height)
            out.heights.emplace_back(v, depth);
        else
            out.planes.push_back(v);
    }
}

// `_cone_census(sides, k_p, k_m, a, planes)` (momwire#1595 option A), with
// `_cone_candidates`, `_cone_fans` and `_ConeIndex` (momwire#2234), step for
// step.
std::vector<Cone> cone_census(const std::vector<Side> &sides, double k_p, cd k_m, double a,
                              const std::vector<double> &planes, PlanStats &st, uintptr_t cancel_flag) {
    std::vector<Cone> taken;
    if (!use_cone()) return taken;
    struct Per {
        Grouped g;
        std::vector<double> below;  // (n, 3)
        std::vector<char> lone;
    };
    std::vector<Per> per;
    std::vector<std::pair<double, double>> cand;  // (beta, zf)
    for (const Side &sd : sides) {
        Per P;
        for (size_t i = 0; i < sd.below.size() / 3; i++) {
            const double zq = sd.below[3 * i + 2];
            if (!(zq < 0.0)) continue;
            if (!planes.empty() && std::binary_search(planes.begin(), planes.end(), zq)) continue;
            P.below.insert(P.below.end(), sd.below.begin() + 3 * i, sd.below.begin() + 3 * i + 3);
        }
        const size_t nb = P.below.size() / 3;
        if (nb < 2) continue;
        P.g = grouped(sd.above);
        // lone: the below node's exact (x, y) holds one depth
        std::map<std::pair<double, double>, std::set<double>> depths;
        for (size_t i = 0; i < nb; i++)
            depths[{P.below[3 * i] + 0.0, P.below[3 * i + 1] + 0.0}].insert(P.below[3 * i + 2] + 0.0);
        P.lone.resize(nb);
        for (size_t i = 0; i < nb; i++)
            P.lone[i] = depths[{P.below[3 * i] + 0.0, P.below[3 * i + 1] + 0.0}].size() == 1;
        // `_cone_candidates`
        std::vector<double> u(nb);
        for (size_t g = 0; g < P.g.gx.size(); g++) {
            for (size_t i = 0; i < nb; i++)
                u[i] = std::hypot(P.below[3 * i] - P.g.gx[g], P.below[3 * i + 1] - P.g.gy[g]);
            for (size_t i = 0; i + 1 < nb; i++) {
                const double du = u[i + 1] - u[i];
                if (!(du != 0.0)) continue;
                const double w0 = P.below[3 * i + 2], u0 = u[i];
                const double beta = (P.below[3 * (i + 1) + 2] - w0) / du;
                const double c = w0 - beta * u0;
                if (beta <= -CONE_BETA_MIN && c <= CONE_MARGIN * (u0 + std::fabs(w0)))
                    cand.emplace_back(beta, c < 0.0 ? c : 0.0);
            }
        }
        per.push_back(std::move(P));
    }
    if (cand.empty()) return taken;
    // `_cone_fans`
    std::sort(cand.begin(), cand.end());
    struct Seed {
        double zf, bmin, bmax;
        size_t n;
    };
    std::vector<Seed> seeds;
    const size_t n = cand.size();
    for (size_t i = 0; i < n;) {
        const double thr = cand[i].first + CONE_FAN_REL * std::fabs(cand[i].first);
        size_t j = static_cast<size_t>(std::upper_bound(cand.begin(), cand.end(), thr,
                                                         [](double t, const std::pair<double, double> &e) {
                                                             return t < e.first;
                                                         }) -
                                       cand.begin());
        j = std::max(j, i + 1);
        std::vector<std::pair<double, double>> run;  // (zf, beta)
        for (size_t q = i; q < j; q++) run.emplace_back(cand[q].second, cand[q].first);
        std::sort(run.begin(), run.end());
        for (size_t k = 0; k < run.size();) {
            const double z0 = run[k].first;
            const double tol = CONE_FAN_REL * cone_d(z0, a);
            size_t e = static_cast<size_t>(std::upper_bound(run.begin(), run.end(), z0 + tol,
                                                             [](double t, const std::pair<double, double> &x) {
                                                                 return t < x.first;
                                                             }) -
                                           run.begin());
            e = std::max(e, k + 1);
            double bmin = run[k].second, bmax = run[k].second;
            for (size_t q = k; q < e; q++) {
                bmin = std::min(bmin, run[q].second);
                bmax = std::max(bmax, run[q].second);
            }
            seeds.push_back(Seed{std::fabs(z0) <= tol ? 0.0 : z0, bmin, bmax, e - k});
            k = e;
        }
        i = j;
    }
    const double w = CONE_ROW_WORTH;
    // The fans the census costs, each (zf, w_lo, w_hi) (`_cone_window`).
    std::vector<std::tuple<double, double, double>> fans;
    for (const Seed &sd : seeds) {
        if (sd.n < 2) continue;
        fans.emplace_back(sd.zf, sd.bmin - CONE_FAN_REL * std::fabs(sd.bmin),
                          sd.bmax + CONE_FAN_REL * std::fabs(sd.bmin));
    }
    if (fans.empty()) return taken;
    // `_ConeIndex` (momwire#2234): every (side, group, node) pair a fan could
    // hold, sorted by (u bin, z' / u); a fan reads its per-bin key ranges and
    // cuts them with the per-group test (the same rho, u and slope). Pairs
    // outside every fan's reach are not indexed.
    double z_lo = std::get<0>(fans[0]), z_hi = z_lo;
    double w_lo = std::get<1>(fans[0]), w_hi = std::get<2>(fans[0]);
    for (const auto &f : fans) {
        z_lo = std::min(z_lo, std::get<0>(f));
        z_hi = std::max(z_hi, std::get<0>(f));
        w_lo = std::min(w_lo, std::get<1>(f));
        w_hi = std::max(w_hi, std::get<2>(f));
    }
    const double z_abs = std::max(std::fabs(z_lo), std::fabs(z_hi));
    // A pair as its key, its (group, node) over every side, and its u bin
    // (`_ConeIndex._pairs`): 24 bytes; rho, u and the slope are recomputed for
    // a fan's candidates by the per-group test's own operations.
    struct Pair {
        double key;
        uint32_t group, node;
        int32_t bin;
    };
    std::vector<double> gx, gy, bx, by, bz;
    std::vector<char> lone;
    std::vector<std::vector<double>> zs_of;
    for (const Per &P : per) {
        for (size_t g = 0; g < P.g.gx.size(); g++) {
            std::vector<double> zs;
            for (double zv : P.g.vals[g])
                if (zv >= 0.0) zs.push_back(zv);
            zs_of.push_back(std::move(zs));
        }
    }
    std::vector<Pair> pairs;
    for (const Per &P : per) {
        const size_t nb = P.below.size() / 3;
        const uint32_t g_at = static_cast<uint32_t>(gx.size()), n_at = static_cast<uint32_t>(bx.size());
        for (size_t i = 0; i < nb; i++) {
            bx.push_back(P.below[3 * i]);
            by.push_back(P.below[3 * i + 1]);
            bz.push_back(P.below[3 * i + 2]);
            lone.push_back(P.lone[i]);
        }
        for (size_t g = 0; g < P.g.gx.size(); g++) {
            gx.push_back(P.g.gx[g]);
            gy.push_back(P.g.gy[g]);
            if (zs_of[g_at + g].empty()) continue;
            for (size_t i = 0; i < nb; i++) {
                const double rho_b =
                    std::hypot(std::hypot(P.below[3 * i] - P.g.gx[g], P.below[3 * i + 1] - P.g.gy[g]), a);
                if (!(rho_b > a)) continue;
                const double u = cone_u(rho_b, a);
                if (!(u > 0.0)) continue;
                const double key = P.below[3 * i + 2] / u;
                const double s = CONE_INDEX_SLACK * (std::fabs(w_lo) + std::fabs(w_hi) + 2.0 * z_abs / u);
                if (!(key - z_lo / u >= w_lo - s && key - z_hi / u <= w_hi + s)) continue;
                int e = 0;
                const double m = std::frexp(u, &e);
                pairs.push_back(Pair{key, g_at + static_cast<uint32_t>(g), n_at + static_cast<uint32_t>(i),
                                     e * CONE_INDEX_BINS + static_cast<int32_t>(std::floor((m - 0.5) * (2 * CONE_INDEX_BINS)))});
            }
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const Pair &x, const Pair &y) {
        return x.bin != y.bin ? x.bin < y.bin : x.key < y.key;
    });
    // Bin b = e B + j holds u in [(1/2 + j / 2B) 2^e, (1/2 + (j + 1) / 2B) 2^e).
    struct Bin {
        size_t i0, i1;
        double u_lo, u_hi;
    };
    std::vector<Bin> bins;
    for (size_t k = 0; k < pairs.size(); k++) {
        if (bins.empty() || pairs[k].bin != pairs[bins.back().i0].bin) {
            const int32_t b = pairs[k].bin;
            const int32_t e = b >= 0 ? b / CONE_INDEX_BINS : -((-b + CONE_INDEX_BINS - 1) / CONE_INDEX_BINS);
            const int32_t jb = b - e * CONE_INDEX_BINS;
            bins.push_back(Bin{k, k, std::ldexp(0.5 + jb / (2.0 * CONE_INDEX_BINS), e),
                               std::ldexp(0.5 + (jb + 1) / (2.0 * CONE_INDEX_BINS), e)});
        }
        bins.back().i1 = k + 1;
    }
    const auto key_less = [](const Pair &x, double v) { return x.key < v; };
    const auto less_key = [](double v, const Pair &x) { return v < x.key; };
    // `claimed`: the pairs a taken fan holds.
    std::vector<char> claimed(pairs.size(), 0);
    for (const auto &fan : fans) {
        poll(cancel_flag);
        const double zf = std::get<0>(fan), wlo = std::get<1>(fan), whi = std::get<2>(fan);
        const double d0 = cone_d(zf, a);
        double blo = std::numeric_limits<double>::infinity(), bhi = -blo, u_reach = 0.0;
        bool hit = false;
        std::set<double> zset;
        // distinct (rho, z) rows and credited rho: sorted and deduplicated
        // once below (a set of ~1e5 pairs was most of the census's time)
        std::vector<std::pair<double, double>> credit;  // (rho, u) of lone supporters
        // the hits' (rho, heights) blocks, one per group; distinct rows are
        // counted after, per distinct rho as flags over the fan's heights (no
        // pair sort)
        std::vector<std::pair<std::vector<double>, std::vector<double>>> blocks;
        std::map<uint32_t, size_t> block_of;
        std::vector<size_t> held;
        for (const Bin &b : bins) {
            const double t1 = zf / b.u_lo, t2 = zf / b.u_hi;
            const double s = CONE_INDEX_SLACK * (std::fabs(wlo) + std::fabs(whi) + 2.0 * std::fabs(t1));
            const double lo = wlo + std::min(t1, t2) - s, hi = whi + std::max(t1, t2) + s;
            if (!(lo <= hi)) continue;
            const size_t k0 = static_cast<size_t>(
                std::lower_bound(pairs.begin() + b.i0, pairs.begin() + b.i1, lo, key_less) - pairs.begin());
            const size_t k1 = static_cast<size_t>(
                std::upper_bound(pairs.begin() + b.i0, pairs.begin() + b.i1, hi, less_key) - pairs.begin());
            for (size_t k = k0; k < k1; k++) {
                if (claimed[k]) continue;
                const uint32_t g = pairs[k].group, i = pairs[k].node;
                // the per-group test's operations
                const double rho_b = std::hypot(std::hypot(bx[i] - gx[g], by[i] - gy[g]), a);
                const double u = cone_u(rho_b, a);
                const double sl = (bz[i] - zf) / u;
                if (!(sl >= wlo && sl <= whi)) continue;
                hit = true;
                held.push_back(k);
                blo = std::min(blo, sl);
                bhi = std::max(bhi, sl);
                u_reach = std::max(u_reach, u);
                if (lone[i]) credit.emplace_back(rho_b, u);
                const auto at = block_of.emplace(g, blocks.size());
                if (at.second) {
                    for (double zv : zs_of[g]) zset.insert(zv + 0.0);
                    blocks.emplace_back(std::vector<double>(), zs_of[g]);
                }
                blocks[at.first->second].first.push_back(rho_b);
            }
        }
        if (!hit) continue;
        std::vector<double> zv(zset.begin(), zset.end());
        std::vector<double> rhos;
        for (const auto &b : blocks) rhos.insert(rhos.end(), b.first.begin(), b.first.end());
        std::sort(rhos.begin(), rhos.end());
        rhos.erase(std::unique(rhos.begin(), rhos.end()), rhos.end());
        const size_t nzv = zv.size();
        std::vector<char> flag(rhos.size() * nzv, 0);
        for (const auto &b : blocks) {
            std::vector<size_t> zi;
            for (double z : b.second)
                zi.push_back(static_cast<size_t>(std::lower_bound(zv.begin(), zv.end(), z + 0.0) - zv.begin()));
            for (double r : b.first) {
                const size_t ri = static_cast<size_t>(std::lower_bound(rhos.begin(), rhos.end(), r) - rhos.begin());
                for (size_t j : zi) flag[ri * nzv + j] = 1;
            }
        }
        int64_t n_all = 0;
        for (char f : flag) n_all += f;
        std::vector<double> ru(rhos.size());
        for (size_t r = 0; r < rhos.size(); r++) ru[r] = cone_u(rhos[r], a);
        // the fan's step, its bound and its coarse pair (`_cone_census`)
        const double fan_f = (cabs(k_m) * u_reach + 3.0) * (bhi - blo);
        const double fan_err = fan_f * fan_f / 8.0;
        int p_fan = 0;
        if (bhi != blo) {
            p_fan = CONE_FAN_PS[5];
            for (int q = 0; q < 6; q++)
                if (CONE_FAN_E[q] * fan_f <= CONE_FAN_TOL) {
                    p_fan = CONE_FAN_PS[q];
                    break;
                }
        }
        const double surfaces = bhi == blo ? 1.0 : 1.0 + 2.0 * p_fan / CONE_P;
        // the corner size with the greatest net, the least on a tie
        bool have = false;
        double best_net = 0.0, d = d0, best_d = d0, best_rows = 0.0;
        double dd = d0;
        for (int step = 0; step <= CONE_D_STEPS; step++) {
            int64_t in_corner = 0;
            const size_t z_below = static_cast<size_t>(std::lower_bound(zv.begin(), zv.end(), dd) - zv.begin());
            for (size_t r = 0; r < rhos.size(); r++)
                if (ru[r] < dd)
                    for (size_t j = 0; j < z_below; j++) in_corner += flag[r * nzv + j];
            const double n_rows = static_cast<double>(n_all - in_corner);
            std::vector<double> cr;
            for (const auto &q : credit)
                if (q.second >= dd) cr.push_back(q.first);
            std::sort(cr.begin(), cr.end());
            const double n_credit = static_cast<double>(std::unique(cr.begin(), cr.end()) - cr.begin());
            const std::pair<int64_t, int64_t> cc = cone_columns(k_p, k_m, dd, u_reach);
            int64_t n_far = 0;
            for (double z : zv) n_far += z >= dd ? 1 : 0;
            const double members = static_cast<double>((cc.first - cc.second) * static_cast<int64_t>(zv.size()) +
                                                        cc.second * n_far);
            const double cost =
                surfaces * (static_cast<double>(cc.first) + members * w) + n_rows * w * CONE_ROW_INTERP;
            const double net = n_credit + n_rows * w - cost;
            if (!have || net > best_net) {
                have = true;
                best_net = net;
                best_d = dd;
                best_rows = n_rows;
            }
            dd *= 2.0;
            if (dd > 0.25 * u_reach) break;
        }
        d = best_d;
        if (best_rows < SHEET_MIN_ROWS || best_net < 0.0 || fan_err > CONE_FAN_ERR) {
            st.cone_declined_rows += static_cast<int64_t>(best_rows);
            continue;
        }
        for (size_t k : held) claimed[k] = 1;
        taken.push_back(Cone{zf, blo, bhi, d, zv, p_fan});
    }
    return taken;
}

}  // namespace

SheetPlan sheet_plan(double k_p, cd k_m, const std::vector<NodePair> &specs, double wire_radius, PlanStats *stats,
                     uintptr_t cancel_flag) {
    PlanStats own;
    PlanStats &st = stats != nullptr ? *stats : own;
    std::vector<Side> sides;
    for (const NodePair &np_ : specs) {
        Side sd;
        for (size_t i = 0; i < np_.n_above; i++) {
            const double *q = np_.above + 3 * i;
            if (std::isfinite(q[0]) && std::isfinite(q[1]) && std::isfinite(q[2]) && q[2] >= 0.0)
                sd.above.insert(sd.above.end(), q, q + 3);
        }
        for (size_t i = 0; i < np_.n_below; i++) {
            const double *q = np_.below + 3 * i;
            if (std::isfinite(q[0]) && std::isfinite(q[1]) && std::isfinite(q[2]) && q[2] <= 0.0)
                sd.below.insert(sd.below.end(), q, q + 3);
        }
        if (!sd.above.empty() && !sd.below.empty()) sides.push_back(std::move(sd));
    }
    Census planes, heights;
    census(sides, false, k_p, k_m, wire_radius, {}, planes, false, st, cancel_flag);
    std::vector<double> skip = planes.planes;
    std::sort(skip.begin(), skip.end());
    std::vector<Cone> cones = cone_census(sides, k_p, k_m, wire_radius, skip, st, cancel_flag);
    std::vector<double> rep_v, rep_lo, rep_hi;
    const bool recal = active_features().height_sheet_recal;
    if (recal) {
        // momwire#1860 L2: the height census on snapped heights
        std::vector<double> zall;
        for (const Side &sd : sides)
            for (size_t i = 0; i < sd.above.size() / 3; i++) zall.push_back(sd.above[3 * i + 2]);
        std::vector<double> snapped;
        snap_heights(zall, snapped, rep_v, rep_lo, rep_hi);
        std::vector<Side> h_sides = sides;
        size_t off = 0;
        for (Side &sd : h_sides)
            for (size_t i = 0; i < sd.above.size() / 3; i++) sd.above[3 * i + 2] = snapped[off++];
        census(h_sides, true, k_p, k_m, wire_radius, skip, heights, true, st, cancel_flag);
    } else {
        census(sides, true, k_p, k_m, wire_radius, skip, heights, false, st, cancel_flag);
    }
    SheetPlan plan;
    plan.planes = planes.planes;
    std::sort(plan.planes.begin(), plan.planes.end());
    plan.cones = std::move(cones);
    plan.fold = wire_radius;
    std::vector<std::pair<double, double>> hd = heights.heights;
    std::sort(hd.begin(), hd.end());
    for (auto &p : hd) {
        plan.heights.push_back(p.first);
        plan.depths.push_back(p.second);
        if (recal) {
            // `np.searchsorted(rep, h)`: h is a run's representative
            const size_t i = static_cast<size_t>(std::lower_bound(rep_v.begin(), rep_v.end(), p.first) - rep_v.begin());
            plan.lo.push_back(rep_lo[i]);
            plan.hi.push_back(rep_hi[i]);
        }
    }
    return plan;
}

// --------------------------------------------------------------------------
// `crossing_cheb`'s table (`_crossing_cheb_inline.h`, `CrossingCheb` in the
// header).

namespace {

struct RowKey {
    uint64_t a, b, c;
    bool operator==(const RowKey &o) const { return a == o.a && b == o.b && c == o.c; }
    bool operator<(const RowKey &o) const { return a != o.a ? a < o.a : b != o.b ? b < o.b : c < o.c; }
};
struct RowKeyHash {
    size_t operator()(const RowKey &k) const {
        const uint64_t h = (k.a * 0x9E3779B97F4A7C15ull) ^ ((k.b + 0x632BE59BD9B4E019ull) * 0xC2B2AE3D27D4EB4Full) ^
                           ((k.c + 0x165667B19E3779F9ull) * 0xff51afd7ed558ccdull);
        return static_cast<size_t>(h ^ (h >> 29));
    }
};
// -0.0 and 0.0 one key, as the memo's.
RowKey row_key(const double *r) { return RowKey{bits(r[0] + 0.0), bits(r[1] + 0.0), bits(r[2] + 0.0)}; }

std::mutex g_cheb_count_mu;
CrossingChebCounts g_cheb_counts;
std::atomic<int> g_cheb_check_per_box{0};
std::atomic<size_t> g_cheb_max_built{0};  // 0: `xcheb::MAX_BUILT`
std::atomic<int64_t> g_cheb_min_node_pairs{0};  // 0: the scope (CROSSING_CHEB_MIN_*)
std::atomic<bool> g_cheb_preload{true};  // TEST-ONLY false: `preload` builds nothing
std::atomic<bool> g_cheb_depth_cache{true};  // TEST-ONLY false: `contract` whole, the reference

}  // namespace

struct CrossingCheb::Impl {
    Evaluator ev;
    xcheb::Table tab;
    std::unordered_map<RowKey, Six, RowKeyHash> exact;  // the twin's rows
    int64_t boxes = 0, nodes = 0;
    bool declined = false;  // a prepare threw Declined: no fill of the table's
    mutable std::atomic<int64_t> table_rows{0}, exact_rows{0}, depth_hits{0}, depth_misses{0};
    Impl(const Evaluator &e, const double ext[3]) : ev(e), tab(e.k_p, e.k_m, ext) {}

    // `n` table rows read, `hits` of them on a thread's held depth sums.
    void count_depth(bool cached, int64_t hits, int64_t n) const {
        if (!cached) return;
        depth_hits.fetch_add(hits, std::memory_order_relaxed);
        depth_misses.fetch_add(n - hits, std::memory_order_relaxed);
    }

    // The boxes `need` (ascending, none built) in one twin call, or Declined
    // past the table's limit.
    void build(const std::vector<size_t> &need) {
        const size_t cap = g_cheb_max_built.load() ? g_cheb_max_built.load() : xcheb::MAX_BUILT;
        if (static_cast<size_t>(boxes) + need.size() > cap) {
            declined = true;
            throw Declined("crossing_cheb: the fill's rows need more boxes than a table holds");
        }
        if (need.empty()) return;
        nodes += static_cast<int64_t>(tab.build(ev, need));
        boxes += static_cast<int64_t>(need.size());
    }

    // The twin's rows among `cand` ((n, 3), repeats allowed) not yet held,
    // evaluated and kept: distinct, sorted by their bits, so the column
    // grouping (and so each value) is the same whatever order they came in.
    void twin_rows(const std::vector<double> &cand) {
        std::map<RowKey, size_t> todo;
        for (size_t i = 0; i < cand.size() / 3; i++) {
            const RowKey k = row_key(&cand[3 * i]);
            if (!exact.count(k)) todo.emplace(k, i);
        }
        if (exact.size() + todo.size() > xcheb::MAX_TWIN_ROWS) {
            declined = true;
            throw Declined("crossing_cheb: the fill hands the column twin more rows than a table holds");
        }
        if (todo.empty()) return;
        std::vector<double> sub;
        sub.reserve(3 * todo.size());
        for (const auto &kv : todo) sub.insert(sub.end(), &cand[3 * kv.second], &cand[3 * kv.second] + 3);
        std::vector<Six> got(todo.size());
        // `column_twin` without the momwire#1860 L5 table: an exact row.
        const size_t m = todo.size();
        std::map<uint64_t, size_t> col_of;
        std::vector<double> rho_c;
        std::vector<std::vector<size_t>> mem;
        for (size_t i = 0; i < m; i++) {
            auto it = col_of.find(bits(sub[3 * i] + 0.0));
            if (it == col_of.end()) {
                it = col_of.emplace(bits(sub[3 * i] + 0.0), rho_c.size()).first;
                rho_c.push_back(sub[3 * i]);
                mem.emplace_back();
            }
            mem[it->second].push_back(i);
        }
        std::vector<std::ptrdiff_t> off(1, 0);
        std::vector<double> zs, zps;
        std::vector<size_t> who;
        for (size_t q = 0; q < rho_c.size(); q++) {
            for (size_t i : mem[q]) {
                zs.push_back(sub[3 * i + 1]);
                zps.push_back(sub[3 * i + 2]);
                who.push_back(i);
            }
            off.push_back(static_cast<std::ptrdiff_t>(zs.size()));
        }
        std::vector<cd> f(m * N_KEYS);
        twin_call(ev, rho_c, off, zs, zps, nullptr, f.data());
        for (size_t r = 0; r < m; r++)
            for (int k = 0; k < N_KEYS; k++) got[who[r]][static_cast<size_t>(k)] = f[r * N_KEYS + k];
        for (size_t i = 0; i < m; i++) exact.emplace(row_key(&sub[3 * i]), got[i]);
    }
};

CrossingCheb::CrossingCheb(const Evaluator &ev, double rho_max, double z_max, double d_max) {
    const double ext[3] = {rho_max, z_max, d_max};
    p_.reset(new Impl(ev, ext));
}

CrossingCheb::~CrossingCheb() {
    std::lock_guard<std::mutex> lock(g_cheb_count_mu);
    CrossingChebCounts &c = g_cheb_counts;
    if (!p_->tab.ok() || p_->declined) return;
    c.fills++;
    c.boxes += p_->boxes;
    c.nodes += p_->nodes;
    c.table_rows += p_->table_rows.load();
    c.exact_rows += p_->exact_rows.load();
    c.depth_hits += p_->depth_hits.load();
    c.depth_misses += p_->depth_misses.load();
}

bool CrossingCheb::ok() const { return p_->tab.ok(); }

CrossingCheb::Need CrossingCheb::need() const {
    Need n;
    n.box.assign(p_->tab.n_boxes(), 0);
    return n;
}

void CrossingCheb::mark(const double *rows, size_t m, Need &n) const {
    const xcheb::Table &T = p_->tab;
    for (size_t i = 0; i < m; i++) {
        const double *r = rows + 3 * i;
        size_t b;
        double t[3];
        if (T.locate(r[0], r[1], -r[2], b, t)) {
            if (!T.built(b)) n.box[b] = 1;
        } else if (!p_->exact.count(row_key(r))) {
            n.exact.insert(n.exact.end(), r, r + 3);
        }
    }
}

void CrossingCheb::merge(Need &into, Need &from) {
    for (size_t b = 0; b < from.box.size(); b++) into.box[b] |= from.box[b];
    into.exact.insert(into.exact.end(), from.exact.begin(), from.exact.end());
    std::vector<double>().swap(from.exact);
}

void CrossingCheb::prepare(Need &n) {
    xcheb::Table &T = p_->tab;
    std::vector<size_t> boxes;
    for (size_t b = 0; b < n.box.size(); b++)
        if (n.box[b] && !T.built(b)) boxes.push_back(b);
    p_->build(boxes);
    std::fill(n.box.begin(), n.box.end(), 0);
    p_->twin_rows(n.exact);
    std::vector<double>().swap(n.exact);
}

void CrossingCheb::serve(const double *rows, size_t m, Six *out) {
    if (m == 0) return;
    const xcheb::Table &T = p_->tab;
    // Per row its box, or the twin's (TWIN), or a non-finite row (RAW), which
    // goes to `column_twin` as `evaluate_fresh` would send it, unkept.
    constexpr size_t TWIN = ~size_t(0), RAW = TWIN - 1;
    std::vector<size_t> box(m);
    std::vector<double> tt(3 * m);
    const std::ptrdiff_t mm = static_cast<std::ptrdiff_t>(m);
#if defined(_OPENMP)
    int nt = omp_get_max_threads();
    if (p_->ev.n_threads > 0) nt = std::min(nt, p_->ev.n_threads);
    if (m < 4096) nt = 1;
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
#endif
    for (std::ptrdiff_t ip = 0; ip < mm; ip++) {
        const size_t i = static_cast<size_t>(ip);
        const double *r = rows + 3 * i;
        size_t b = 0;
        if (!(std::isfinite(r[0]) && std::isfinite(r[1]) && std::isfinite(r[2])))
            box[i] = RAW;
        else if (r[1] >= 0.0 && r[2] <= 0.0 && T.locate(r[0], r[1], -r[2], b, &tt[3 * i]))
            box[i] = b;
        else
            box[i] = TWIN;
    }
    std::vector<size_t> fresh;
    std::vector<double> twin, raw;
    for (size_t i = 0; i < m; i++) {
        const double *r = rows + 3 * i;
        if (box[i] == RAW)
            raw.insert(raw.end(), r, r + 3);
        else if (box[i] == TWIN)
            twin.insert(twin.end(), r, r + 3);
        else if (!T.built(box[i]))
            fresh.push_back(box[i]);
    }
    std::sort(fresh.begin(), fresh.end());
    fresh.erase(std::unique(fresh.begin(), fresh.end()), fresh.end());
    p_->build(fresh);
    p_->twin_rows(twin);
    std::vector<Six> raw_out(raw.size() / 3);
    if (!raw_out.empty()) column_twin(p_->ev, raw.data(), raw_out.size(), nullptr, nullptr, raw_out.data());
    const bool cached = g_cheb_depth_cache.load(std::memory_order_relaxed);
    int64_t hits = 0;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1) reduction(+ : hits)
#endif
    for (std::ptrdiff_t ip = 0; ip < mm; ip++) {
        const size_t i = static_cast<size_t>(ip);
        const double *r = rows + 3 * i;
        if (box[i] < RAW) hits += T.lookup(box[i], &tt[3 * i], r[0], r[1], r[2], out[i], cached);
    }
    int64_t from_table = 0;
    size_t q = 0;
    for (size_t i = 0; i < m; i++) {
        if (box[i] < RAW) {
            from_table++;
        } else if (box[i] == RAW) {
            out[i] = raw_out[q++];
        } else {
            out[i] = p_->exact.at(row_key(rows + 3 * i));
        }
    }
    p_->table_rows.fetch_add(from_table, std::memory_order_relaxed);
    p_->exact_rows.fetch_add(static_cast<int64_t>(m) - from_table, std::memory_order_relaxed);
    p_->count_depth(cached, hits, from_table);
}

void CrossingCheb::preload(const double *re, const double *z, const double *zp, size_t n) {
    if (n == 0 || !g_cheb_preload.load()) return;
    const xcheb::Table &T = p_->tab;
    // `serve`'s classification, row for row: a non-finite row goes to the
    // twin unkept (no state), a located one reads its box, the rest are the
    // twin's rows. Each chunk of the rows collects its own, and the twin's
    // rows are joined in chunk order: the rows' order, which decides which
    // of two spellings of one key (-0.0 / 0.0) the twin is handed.
    int nt = 1;
#if defined(_OPENMP)
    nt = omp_get_max_threads();
    if (p_->ev.n_threads > 0) nt = std::min(nt, p_->ev.n_threads);
    if (n < 4096) nt = 1;
#endif
    std::vector<std::vector<size_t>> fresh_c(static_cast<size_t>(nt));
    std::vector<std::vector<double>> twin_c(static_cast<size_t>(nt));
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static, 1) num_threads(nt) if (nt > 1)
#endif
    for (int c = 0; c < nt; c++) {
        const size_t i0 = n * static_cast<size_t>(c) / static_cast<size_t>(nt);
        const size_t i1 = n * static_cast<size_t>(c + 1) / static_cast<size_t>(nt);
        std::vector<size_t> &fr = fresh_c[static_cast<size_t>(c)];
        std::vector<double> &tw = twin_c[static_cast<size_t>(c)];
        size_t last = ~size_t(0);
        for (size_t i = i0; i < i1; i++) {
            if (!(std::isfinite(re[i]) && std::isfinite(z[i]) && std::isfinite(zp[i]))) continue;
            size_t b = 0;
            double t[3];
            if (z[i] >= 0.0 && zp[i] <= 0.0 && T.locate(re[i], z[i], -zp[i], b, t)) {
                if (b != last && !T.built(b)) fr.push_back(b);
                last = b;
            } else {
                tw.push_back(re[i]);
                tw.push_back(z[i]);
                tw.push_back(zp[i]);
            }
        }
    }
    std::vector<size_t> fresh;
    std::vector<double> twin;
    for (int c = 0; c < nt; c++) {
        fresh.insert(fresh.end(), fresh_c[static_cast<size_t>(c)].begin(), fresh_c[static_cast<size_t>(c)].end());
        twin.insert(twin.end(), twin_c[static_cast<size_t>(c)].begin(), twin_c[static_cast<size_t>(c)].end());
    }
    std::sort(fresh.begin(), fresh.end());
    fresh.erase(std::unique(fresh.begin(), fresh.end()), fresh.end());
    p_->build(fresh);
    p_->twin_rows(twin);
}

bool CrossingCheb::settled(const double *re, const double *z, const double *zp, size_t n) const {
    const xcheb::Table &T = p_->tab;
    for (size_t i = 0; i < n; i++) {
        if (!(std::isfinite(re[i]) && std::isfinite(z[i]) && std::isfinite(zp[i]))) continue;
        size_t b = 0;
        double t[3];
        if (z[i] >= 0.0 && zp[i] <= 0.0 && T.locate(re[i], z[i], -zp[i], b, t)) {
            if (!T.built(b)) return false;
            continue;
        }
        const double r[3] = {re[i], z[i], zp[i]};
        if (!p_->exact.count(row_key(r))) return false;
    }
    return true;
}

void CrossingCheb::rows(const double *rows, size_t m, Six *out) const {
    const xcheb::Table &T = p_->tab;
    const bool cached = g_cheb_depth_cache.load(std::memory_order_relaxed);
    int64_t from_table = 0, hits = 0;
    for (size_t i = 0; i < m; i++) {
        const double *r = rows + 3 * i;
        size_t b;
        double t[3];
        if (T.locate(r[0], r[1], -r[2], b, t)) {
            if (!T.built(b)) throw std::logic_error("crossing_cheb: a row read from a box no prepare built");
            hits += T.lookup(b, t, r[0], r[1], r[2], out[i], cached);
            from_table++;
            continue;
        }
        const auto it = p_->exact.find(row_key(r));
        if (it == p_->exact.end()) throw std::logic_error("crossing_cheb: a twin row no prepare evaluated");
        out[i] = it->second;
    }
    p_->table_rows.fetch_add(from_table, std::memory_order_relaxed);
    p_->exact_rows.fetch_add(static_cast<int64_t>(m) - from_table, std::memory_order_relaxed);
    p_->count_depth(cached, hits, from_table);
}

CrossingCheb::Check CrossingCheb::check(int per_box) {
    Check out;
    const xcheb::Table &T = p_->tab;
    // Fixed interior coordinates, none a Chebyshev-Lobatto node of either
    // degree: an additive recurrence on the golden ratio's fractional part.
    std::vector<size_t> built;
    for (size_t b = 0; b < T.n_boxes(); b++)
        if (T.built(b)) built.push_back(b);
    std::vector<double> pts, ts;
    std::vector<size_t> owner;
    for (size_t b : built)
        for (int j = 0; j < per_box; j++) {
            const double t[3] = {std::fmod(0.1234 + 0.6180339887 * (j + 1), 1.0),
                                 std::fmod(0.3456 + 0.7548776662 * (j + 1), 1.0),
                                 std::fmod(0.5678 + 0.5698402910 * (j + 1), 1.0)};
            double q[3];
            T.point(b, t, q);
            // a point the table hands the twin is not the box's to check
            size_t bb;
            double tt[3];
            if (!T.locate(q[0], q[1], q[2], bb, tt) || bb != b) continue;
            pts.insert(pts.end(), {q[0], q[1], -q[2]});
            ts.insert(ts.end(), tt, tt + 3);
            owner.push_back(b);
        }
    const size_t m = owner.size();
    if (!m) return out;
    std::vector<double> rho_c;
    std::vector<std::ptrdiff_t> off(1, 0);
    std::vector<double> zs, zps;
    for (size_t i = 0; i < m; i++) {
        rho_c.push_back(pts[3 * i]);
        zs.push_back(pts[3 * i + 1]);
        zps.push_back(pts[3 * i + 2]);
        off.push_back(static_cast<std::ptrdiff_t>(i + 1));
    }
    std::vector<cd> f(m * N_KEYS);
    twin_call(p_->ev, rho_c, off, zs, zps, nullptr, f.data());
    for (size_t i = 0; i < m; i++) {
        Six tv;
        T.lookup(owner[i], &ts[3 * i], pts[3 * i], pts[3 * i + 1], pts[3 * i + 2], tv, false);
        double emax = 0.0, dmax = 0.0;
        for (int k = 0; k < N_KEYS; k++) {
            emax = std::max(emax, std::abs(f[i * N_KEYS + k]));
            dmax = std::max(dmax, std::abs(tv[static_cast<size_t>(k)] - f[i * N_KEYS + k]));
        }
        const double e = dmax / emax;
        out.points++;
        out.over_1e8 += e > 1e-8;
        if (e > out.worst) {
            out.worst = e;
            for (int a = 0; a < 3; a++) out.at[a] = pts[3 * i + a];
        }
    }
    return out;
}

void CrossingCheb::finish() {
    const int per_box = g_cheb_check_per_box.load();
    if (per_box <= 0 || !ok()) return;
    const Check ch = check(per_box);
    std::lock_guard<std::mutex> lock(g_cheb_count_mu);
    g_cheb_counts.check_points += ch.points;
    g_cheb_counts.check_over_1e8 += ch.over_1e8;
    g_cheb_counts.check_worst = std::max(g_cheb_counts.check_worst, ch.worst);
}

int crossing_cheb_set_check(int per_box) { return g_cheb_check_per_box.exchange(per_box); }

bool crossing_cheb_set_preload(bool on) { return g_cheb_preload.exchange(on); }

bool crossing_cheb_preload_on() { return g_cheb_preload.load(); }

bool crossing_cheb_set_depth_cache(bool on) { return g_cheb_depth_cache.exchange(on); }

size_t crossing_cheb_set_max_built(size_t boxes) { return g_cheb_max_built.exchange(boxes); }

CrossingChebCounts crossing_cheb_counts(bool reset) {
    std::lock_guard<std::mutex> lock(g_cheb_count_mu);
    const CrossingChebCounts c = g_cheb_counts;
    if (reset) g_cheb_counts = CrossingChebCounts{};
    return c;
}

void crossing_cheb_declined() {
    std::lock_guard<std::mutex> lock(g_cheb_count_mu);
    g_cheb_counts.declined++;
}

bool crossing_cheb_scope_holds(const ChebSize &size) {
    const int64_t hook = g_cheb_min_node_pairs.load();
    return size.node_pairs >= (hook ? hook : CROSSING_CHEB_MIN_NODE_PAIRS) ||
           size.plane_pairs >= (hook ? hook : CROSSING_CHEB_MIN_PLANE_PAIRS);
}

bool crossing_cheb_in_scope(const ChebSize &size) {
    if (crossing_cheb_scope_holds(size)) return true;
    std::lock_guard<std::mutex> lock(g_cheb_count_mu);
    g_cheb_counts.small++;
    return false;
}

int64_t crossing_cheb_set_min_node_pairs(int64_t pairs) { return g_cheb_min_node_pairs.exchange(pairs); }

}  // namespace ni_eval
