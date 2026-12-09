import sys
D=sys.argv[1]
def sub(path, old, new, count=1):
    p=f"{D}/{path}"; s=open(p).read(); n=s.count(old)
    if n!=count: raise SystemExit(f"{path}: {n} of {old[:60]!r}")
    open(p,"w").write(s.replace(old,new))
f="_razor_buried_core.cpp"
p=f"{D}/{f}"; s=open(p).read()
i=s.index("#include"); s=s[:i]+'#include "_hca2_atlas_inline.h"  // STUDY hca2-1209 (phase timers)\n'+s[i:]; open(p,"w").write(s)
sub(f, """    const int64_t n = f.n_basis;
    MediumPart a = medium_part(f, false);
    if (somm_below::source() == nullptr) return BELOW_TABLE_MISSING;
    BelowRemainder rem;
    MediumPart b = below_part(f, bm, rem);""", """    const int64_t n = f.n_basis;
    MediumPart a = [&] { hca2::Prof p("above_part"); return medium_part(f, false); }();
    if (somm_below::source() == nullptr) return BELOW_TABLE_MISSING;
    BelowRemainder rem;
    MediumPart b = [&] { hca2::Prof p("below_part"); return below_part(f, bm, rem); }();""")
sub(f, """        fill_part(*big.front, ctx, cancel_flag, below_big ? &bm : nullptr, below_big ? &rem : nullptr);""",
"""        hca2::Prof p(below_big ? "fill_below_medium" : "fill_above_medium");
        fill_part(*big.front, ctx, cancel_flag, below_big ? &bm : nullptr, below_big ? &rem : nullptr);""")
sub(f, """    const cd *zs = fill_part(*small.front, sctx, cancel_flag, below_big ? nullptr : &bm, below_big ? nullptr : &rem);""",
"""    const cd *zs = [&] { hca2::Prof p(below_big ? "fill_above_medium" : "fill_below_medium");
        return fill_part(*small.front, sctx, cancel_flag, below_big ? nullptr : &bm, below_big ? nullptr : &rem); }();""")
sub(f, """        cross_and_load(f, out, cancel_flag);
        return "";""", """        { hca2::Prof p("cross_and_load"); cross_and_load(f, out, cancel_flag); }
        return "";""")
sub(f, """    rem.grid = &src->get(bm.eps_t, s.k, r1, s.omega, MU, hca_sp);""", """    { hca2::Prof p("below_grid_get"); rem.grid = &src->get(bm.eps_t, s.k, r1, s.omega, MU, hca_sp); }""")
g="_razor_front_core.cpp"
sub(g, """std::string Front::prepare_compose(int64_t n_qp_sommerfeld) {
""", """std::string Front::prepare_compose(int64_t n_qp_sommerfeld) {
    hca2::Prof hca2_p("above_prepare_compose");  // STUDY hca2-1209
""")
p=f"{D}/{g}"; s=open(p).read(); s='#include "_hca2_atlas_inline.h"  // STUDY hca2-1209\n'+s; open(p,"w").write(s)
print("ok")
