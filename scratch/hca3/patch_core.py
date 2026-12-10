"""HCA3 B: core leaves (polar, a0 == 0) in the atlas reader: R1 in [0, R0]
below the dyadic shells, located by theta alone."""
import os
os.chdir(os.path.expanduser("~/mw-hca3"))
p = "src/momwire/_hca2_atlas_inline.h"; s = open(p).read()
def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (old, s.count(old))
    s = s.replace(old, new)
rep("""    double rmin = 1e300, rmax = 0;
    // the exact""", """    double rmin = 1e300, rmax = 0;
    // STUDY hca3-1209: core leaves, polar with a0 == 0 (R1 in [0, R0], the R1 = 0
    // Lobatto row from NEC eqs 169-172); not in the shell index, found by theta.
    std::vector<int> core;
    double core_r = 0;
    // the exact""")
rep("""        if ((t.leaves[i].pa >= 0) == (kind == 0)) ids.push_back(static_cast<int>(i));""",
    """        if ((t.leaves[i].pa >= 0) == (kind == 0) && !(kind == 0 && t.leaves[i].a0 == 0.0))
            ids.push_back(static_cast<int>(i));""")
rep("""        if (kind == 0) {
            t.rmin = std::min(t.rmin, L.a0);
            t.rmax = std::max(t.rmax, L.a1);
        }
        t.leaves.push_back(L);""", """        if (kind == 0 && L.a0 == 0.0) {  // STUDY hca3-1209 core leaf
            t.core.push_back(static_cast<int>(t.leaves.size()));
            t.core_r = std::max(t.core_r, L.a1);
        } else if (kind == 0) {
            t.rmin = std::min(t.rmin, L.a0);
            t.rmax = std::max(t.rmax, L.a1);
        }
        t.leaves.push_back(L);""")
rep("""inline const Leaf *in_shell(const Table &t, const std::vector<Shell> &sh, int s, double a, double b) {""",
    """inline const Leaf *in_core(const Table &t, double a, double b) {  // STUDY hca3-1209
    for (int id : t.core) {
        const Leaf &L = t.leaves[id];
        if (a <= L.a1 && b >= L.b0 && b <= L.b1) return &L;
    }
    return nullptr;
}

inline const Leaf *in_shell(const Table &t, const std::vector<Shell> &sh, int s, double a, double b) {""")
old1 = """        a = r1;
        b = th;
        if (!(r1 > 0.0) || t.pshell.empty()) return nullptr;"""
rep(old1, """        a = r1;
        b = th;
        if (!t.core.empty() && r1 < t.p_base) return in_core(t, a, b);  // STUDY hca3-1209
        if (!(r1 > 0.0) || t.pshell.empty()) return nullptr;""")
old2 = """        b = th < 0.0 ? 0.0 : (th > 0.5 * M_PI ? 0.5 * M_PI : th);
        if (!(r1 > 0.0) || t.pshell.empty()) return nullptr;"""
rep(old2, """        b = th < 0.0 ? 0.0 : (th > 0.5 * M_PI ? 0.5 * M_PI : th);
        if (!t.core.empty() && r1 < t.p_base) return in_core(t, a, b);  // STUDY hca3-1209
        if (!(r1 > 0.0) || t.pshell.empty()) return nullptr;""")
rep("""    std::fprintf(stderr, "HCA2: %s loaded: %zu leaves, %zu nodes,""", """    if (!t.core.empty()) std::fprintf(stderr, "HCA3: %zu core leaves, R1 in [0, %.4g]\\n", t.core.size(), t.core_r);
    std::fprintf(stderr, "HCA2: %s loaded: %zu leaves, %zu nodes,""")
open(p, "w").write(s)
print("ok")
