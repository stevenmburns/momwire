"""HCA3 B reference REF-X: MW_HCA3_ALLMISS=1 sends every atlas read (both
families) to the exact pointwise evaluator through the same hooks."""
import os
os.chdir(os.path.expanduser("~/mw-hca3"))
p = "src/momwire/_hca2_atlas_inline.h"; s = open(p).read()
def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (old, s.count(old))
    s = s.replace(old, new)
rep("""    std::vector<int> core;
    double core_r = 0;""", """    std::vector<int> core;
    double core_r = 0;
    bool allmiss = false;  // STUDY hca3-1209 REF-X""")
rep("""    r1 = std::sqrt(rho * rho + hh * hh);
    const bool slab = t.split && r1 > 1.2;""", """    r1 = std::sqrt(rho * rho + hh * hh);
    if (t.allmiss) return nullptr;  // STUDY hca3-1209 REF-X
    const bool slab = t.split && r1 > 1.2;""")
rep("""inline const Leaf *locate_rt(const Table &t, double rho, double hh, double r1, double th, double &a, double &b) {
    const bool slab = t.split && r1 > 1.2;""", """inline const Leaf *locate_rt(const Table &t, double rho, double hh, double r1, double th, double &a, double &b) {
    if (t.allmiss) return nullptr;  // STUDY hca3-1209 REF-X
    const bool slab = t.split && r1 > 1.2;""")
rep("""    t.path = path_from_env();""", """    t.path = path_from_env();
    {
        const char *am = std::getenv("MW_HCA3_ALLMISS");
        t.allmiss = am && *am && *am != '0';
        if (t.allmiss) std::fprintf(stderr, "HCA3 REF-X: every family %d read goes to the exact evaluator\\n", t.fam);
    }""")
open(p, "w").write(s)
print("ok")
