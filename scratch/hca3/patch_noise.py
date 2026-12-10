"""HCA3 C: MW_HCA3_NOISE=delta adds a CONSTANT error of size delta*cm (cm =
MW_HCA3_NOISE_CM, omega mu / 4 pi) to every surface of every leaf, phase
pseudo-random per (leaf, surface): each read moves by exactly delta in the
table metric |dS|/|cm| (above; below to within its weight ~1). Zin's response
is the sensitivity that sets the fit tolerance."""
import os
os.chdir(os.path.expanduser("~/mw-hca3"))
p = "src/momwire/_hca2_atlas_inline.h"; s = open(p).read()
old = """    index_kind(t, 0, t.pshell, t.p_base);
    index_kind(t, 1, t.sshell, t.s_base);"""
new = """    {  // STUDY hca3-1209: MW_HCA3_NOISE (see scratch/hca3/patch_noise.py)
        const char *ne = std::getenv("MW_HCA3_NOISE");
        const char *nc = std::getenv("MW_HCA3_NOISE_CM");
        if (ne && *ne) {
            const double amp = std::atof(ne) * (nc && *nc ? std::atof(nc) : 1.0);
            const char *ns = std::getenv("MW_HCA3_NOISE_SEED");
            unsigned long long st = 0x9E3779B97F4A7C15ULL * (ns && *ns ? std::strtoull(ns, nullptr, 10) + 1 : 1);
            for (size_t i = 0; i < t.leaves.size(); i++)
                for (int q = 0; q < 4; q++) {
                    st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                    const double ph = 2.0 * M_PI * static_cast<double>(st >> 11) / 9007199254740992.0;
                    t.coef[t.leaves[i].off + 2 * q] += amp * std::cos(ph);
                    t.coef[t.leaves[i].off + 2 * q + 1] += amp * std::sin(ph);
                }
            std::fprintf(stderr, "HCA3 NOISE: %g x cm %g added to every leaf's constant term (family %d)\\n",
                         std::atof(ne), nc && *nc ? std::atof(nc) : 1.0, t.fam);
        }
    }
    index_kind(t, 0, t.pshell, t.p_base);
    index_kind(t, 1, t.sshell, t.s_base);"""
assert s.count(old) == 1; s = s.replace(old, new)
open(p, "w").write(s)
print("ok")
