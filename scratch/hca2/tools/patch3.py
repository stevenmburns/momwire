p="/home/smburns/mw-hca2/src/momwire/_razor_front_core.cpp"
s=open(p).read()
old_start=s.index("        const double t[3] = {d[0] / L, d[1] / L, d[2] / L};\n        double rb_min = 1e300;")
old_end=s.index("        int64_t q = cap;", old_start)
new="""        // STUDY hca2-1209: the Bernstein parameter from the focal sum, real
        // arithmetic only. The ellipse through P with foci at the segment
        // ends has (d1 + d2) / L = (rho + 1/rho) / 2, so the smallest rho
        // over the observers is the smallest focal sum's (the same value as
        // the probe-0 complex-root form, at a fraction of its cost).
        const double e2[3] = {ml[0] + d[0], ml[1] + d[1], ml[2] + d[2]};
        double smin = 1e300;
        for (size_t i = 0; i < n_obs; i++) {
            const double *o = obs + 3 * i;
            const double a0 = o[0] - ml[0], a1 = o[1] - ml[1], a2 = o[2] - ml[2];
            const double b0 = o[0] - e2[0], b1 = o[1] - e2[1], b2 = o[2] - e2[2];
            const double sm = std::sqrt(a0 * a0 + a1 * a1 + a2 * a2) + std::sqrt(b0 * b0 + b1 * b1 + b2 * b2);
            smin = sm < smin ? sm : smin;
        }
        const double sl = std::max(smin / L, 1.0);
        const double rb_min = sl + std::sqrt(std::max(sl * sl - 1.0, 0.0));
"""
s=s[:old_start]+new+s[old_end:]
open(p,"w").write(s)
print("ok")
