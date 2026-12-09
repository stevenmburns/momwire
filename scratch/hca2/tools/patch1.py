import re, sys
D = sys.argv[1]
def sub(path, old, new, count=1):
    p = f"{D}/{path}"
    s = open(p).read()
    n = s.count(old)
    if n != count:
        raise SystemExit(f"{path}: expected {count} of {old[:70]!r}, found {n}")
    s = s.replace(old, new)
    open(p, "w").write(s)

# 1. proj_core (above, scalar reads): the atlas first
sub("_accel_somm_proj_inline.h", '#include "_hca_study_inline.h"  // STUDY hca-1208\n',
    '#include "_hca_study_inline.h"  // STUDY hca-1208\n#include "_hca2_atlas_inline.h"  // STUDY hca2-1209\n')
sub("_accel_somm_proj_inline.h", """    proj_r1_theta(G, rho, hh, r1, theta);
    if (hca_study::ref().on) {""", """    proj_r1_theta(G, rho, hh, r1, theta);
    if (hca2::above_on()) {  // STUDY hca2-1209: the vectorised atlas
        hca2::eval1(hca2::above(), rho, hh, surf);
        g = std::polar(1.0 / r1, -k * r1);
        return;
    }
    if (hca_study::ref().on) {""")

# 2. field_proj_batch lanes: the atlas's batch in place of the stencil + surfaces
sub("_somm_proj_core.cpp", "const bool use_lanes = lanes && !hca_study::above().on && !hca_study::ref().on;  // STUDY hca-1208",
    "const bool use_lanes = lanes && !hca_study::above().on && !hca_study::ref().on;  // STUDY hca-1208 (hca2 keeps the lanes)\n    const bool hca2_on = hca2::above_on();  // STUDY hca2-1209")
sub("_somm_proj_core.cpp", "            double dx[B], dy[B], rho[B], r1[B], th[B], gre[B], gim[B];",
    "            double dx[B], dy[B], rho[B], r1[B], th[B], gre[B], gim[B], hhv[B];")
sub("_somm_proj_core.cpp", """                    somm_proj::pair_geometry(ground_z, ox, oy, oz, sx[n], sy[n], sz[n],
                                             dx[b], dy[b], rho[b], hh);
                    somm_proj::proj_r1_theta(G, rho[b], hh, r1[b], th[b]);""",
"""                    somm_proj::pair_geometry(ground_z, ox, oy, oz, sx[n], sy[n], sz[n],
                                             dx[b], dy[b], rho[b], hh);
                    hhv[b] = hh;
                    somm_proj::proj_r1_theta(G, rho[b], hh, r1[b], th[b]);""")
sub("_somm_proj_core.cpp", """                for (int b = 0; b < nq4; b += W)
                    stencil_lanes(G, nR32, nTh32, r1, th, l_reg, l_i0, l_j0,
                                  l_wr, l_wt, b);
                for (int b = 0; b < nq4; ++b)
                    somm_proj_lanes::surfaces_lanes<B, false>(
                        G, l_reg[b], l_i0[b], l_j0[b], l_wr, l_wt, l_sre, l_sim, b);
                // Past the table's edge (momwire#1258): the continuation, per
                // pair, on the read surfaces, exactly as `proj_core` applies it.
                if (G.far.on) {""", """                if (hca2_on) {  // STUDY hca2-1209: the atlas's batch, SoA out
                    hca2::eval_soa_rt(hca2::above(), nq4, rho, hhv, r1, th, &l_sre[0][0], &l_sim[0][0], B);
                } else {
                for (int b = 0; b < nq4; b += W)
                    stencil_lanes(G, nR32, nTh32, r1, th, l_reg, l_i0, l_j0,
                                  l_wr, l_wt, b);
                for (int b = 0; b < nq4; ++b)
                    somm_proj_lanes::surfaces_lanes<B, false>(
                        G, l_reg[b], l_i0[b], l_j0[b], l_wr, l_wt, l_sre, l_sim, b);
                }
                // Past the table's edge (momwire#1258): the continuation, per
                // pair, on the read surfaces, exactly as `proj_core` applies it.
                if (G.far.on && !hca2_on) {""")
# census: nothing to mark when the atlas serves every read
sub("_somm_proj_core.cpp", """                      somm_proj::NodeMarks &marks) {
    // Every pair `field_proj_batch` reads""", """                      somm_proj::NodeMarks &marks) {
    if (hca2::above_on()) return;  // STUDY hca2-1209: no grid read, no census
    // Every pair `field_proj_batch` reads""")
sub("_somm_proj_core.cpp", """                        const double *p1, const double *xg, std::ptrdiff_t ng, somm_proj::NodeMarks &marks) {
""", """                        const double *p1, const double *xg, std::ptrdiff_t ng, somm_proj::NodeMarks &marks) {
    if (hca2::above_on()) return;  // STUDY hca2-1209
""")

# 3. the above grid: params from the lazy view, no node fill, no census
sub("_somm_grid_core.cpp", '#include "_mw_times.h"\n', '#include "_mw_times.h"\n#include "_hca2_atlas_inline.h"  // STUDY hca2-1209\n')
sub("_somm_grid_core.cpp", """const Grid &get_grid_lazy(cd eps_t, double k2, double r1_max, double omega, double mu) {
    const mw_times::Scope timed(mw_times::ground);""", """const Grid &get_grid_lazy(cd eps_t, double k2, double r1_max, double omega, double mu) {
    const mw_times::Scope timed(mw_times::ground);
    hca2::set_params(hca2::above(), eps_t, k2, omega, mu);  // STUDY hca2-1209""")
sub("_somm_grid_core.cpp", """void ensure_nodes(const Grid &view, const std::vector<std::vector<uint8_t>> &need) {
    const mw_times::Scope timed(mw_times::ground);""", """void ensure_nodes(const Grid &view, const std::vector<std::vector<uint8_t>> &need) {
    if (hca2::above_on()) return;  // STUDY hca2-1209: the atlas serves every read
    const mw_times::Scope timed(mw_times::ground);""")
sub("_somm_grid_core.cpp", """bool census_pays_view(const Grid &view, double n_pairs) {
""", """bool census_pays_view(const Grid &view, double n_pairs) {
    if (hca2::above_on()) return false;  // STUDY hca2-1209 (all_nodes_of then ensure_nodes: both no-ops)
""")

# 4. below: lanes path and the scalar stages
sub("_somm_below_proj_core.cpp", "const bool use_lanes = blocked && lanes && !hca_study::below().on;  // STUDY hca-1208",
    "const bool use_lanes = blocked && lanes && !hca_study::below().on;  // STUDY hca-1208 (hca2 keeps the lanes)\n    const bool hca2_on = hca2::below_on();  // STUDY hca2-1209")
sub("_somm_below_proj_core.cpp", """                        const int nq = nb - nb % mw_lanes::W;
                        for (int b = 0; b < nq; b += mw_lanes::W)
                            below_stencil_lanes(
                                G, nR32, nTh32, th_min, th_band_floor_hi,
                                th_band_lo_hi, th_band_hi, r1, th, l_reg, l_i0,
                                l_j0, l_wr, l_wt, b);
                        for (int b = 0; b < nq; ++b)
                            somm_proj_lanes::surfaces_lanes<B, true>(
                                G, l_reg[b], l_i0[b], l_j0[b], l_wr, l_wt,
                                l_sre, l_sim, b);""", """                        const int nq = nb - nb % mw_lanes::W;
                        if (hca2_on) {  // STUDY hca2-1209: the atlas's batch, SoA out
                            hca2::eval_soa_rt(hca2::below(), nq, rho, hh, r1, th, &l_sre[0][0], &l_sim[0][0], B);
                        } else {
                        for (int b = 0; b < nq; b += mw_lanes::W)
                            below_stencil_lanes(
                                G, nR32, nTh32, th_min, th_band_floor_hi,
                                th_band_lo_hi, th_band_hi, r1, th, l_reg, l_i0,
                                l_j0, l_wr, l_wt, b);
                        for (int b = 0; b < nq; ++b)
                            somm_proj_lanes::surfaces_lanes<B, true>(
                                G, l_reg[b], l_i0[b], l_j0[b], l_wr, l_wt,
                                l_sre, l_sim, b);
                        }""")
sub("_somm_below_proj_core.cpp", """                    for (int b = b_lo; b < nb; ++b)
                        below_stencil(G, th_min, th_band_floor_hi,
                                                   th_band_lo_hi, th_band_hi,
                                                   r1[b], th[b], st[b]);
                    for (int b = b_lo; b < nb; ++b)
                        below_surfaces(st[b], surf[b]);""", """                    if (hca2_on) {  // STUDY hca2-1209
                        for (int b = b_lo; b < nb; ++b)
                            hca2::eval1(hca2::below(), rho[b], hh[b], surf[b]);
                    } else {
                    for (int b = b_lo; b < nb; ++b)
                        below_stencil(G, th_min, th_band_floor_hi,
                                                   th_band_lo_hi, th_band_hi,
                                                   r1[b], th[b], st[b]);
                    for (int b = b_lo; b < nb; ++b)
                        below_surfaces(st[b], surf[b]);
                    }""")
sub("_somm_below_proj_core.cpp", """    BelowStencil st;
    below_stencil(G, th_min, th_band_floor_hi, th_band_lo_hi, th_band_hi, r1,
                  theta, st);
    cd surf[4];
    below_surfaces(st, surf);""", """    cd surf[4];
    if (hca2::below_on()) {  // STUDY hca2-1209
        hca2::eval1(hca2::below(), rho, hh, surf);
    } else {
    BelowStencil st;
    below_stencil(G, th_min, th_band_floor_hi, th_band_lo_hi, th_band_hi, r1,
                  theta, st);
    below_surfaces(st, surf);
    }""")

# 5. the below remainder: one run, no lazy fill, no ensure_for
sub("_somm_below_remainder_inline.h", '#include "_hca_study_inline.h"\n', '#include "_hca_study_inline.h"\n#include "_hca2_atlas_inline.h"  // STUDY hca2-1209\n')
sub("_somm_below_remainder_inline.h", """        std::vector<char> before(15);
        for (int r = 0; r < 15; r++) before[r] = grid->regions[r].filled;
        run();""", """        if (hca2::below_on()) {  // STUDY hca2-1209: the atlas serves every read
            hca2::set_params(hca2::below(), grid->key.eps_t, grid->key.k2, grid->key.omega, grid->key.mu);
            run();
            if (m > 0 && S > 0 && mx_r1 > grid->r1_cap) zero_past_cap(pts, m, out);
            return;
        }
        std::vector<char> before(15);
        for (int r = 0; r < 15; r++) before[r] = grid->regions[r].filled;
        run();""")
print("ok")
