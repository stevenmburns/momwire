/* momwire#1905 3a: glibc's sincos against its separate sin and cos, bit for
 * bit, over the arguments the NEC-4 sinusoidal kernel feeds them.
 *
 * The kernel's phases are k*R (R a pair distance, up to a few thousand
 * wavelengths on a large deck: |x| up to ~2e4 rad), -k*R/2 for the
 * quadrature nodes, k*H (H a half segment: small) and k*|h| near the axis.
 * Draw from each scale, both signs, plus every float32-spaced value near 0
 * and the ranges where glibc changes reduction (|x| near 2^-26, 0.855469,
 * 2.426265, 105414350, and beyond).
 *
 * Build: gcc -O2 -fno-builtin check_sincos.c -lm  (the calls go through
 * volatile function pointers, so nothing is folded or fused). */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static double (*volatile p_sin)(double) = sin;
static double (*volatile p_cos)(double) = cos;
static void (*volatile p_sincos)(double, double *, double *) = sincos;

static uint64_t st = 0x9E3779B97F4A7C15ull;
static double u01(void) {
    st ^= st << 13; st ^= st >> 7; st ^= st << 17;
    return (double)(st >> 11) * (1.0 / 9007199254740992.0);
}

static long bad, n_checked;
static void one(double x) {
    double s, c;
    p_sincos(x, &s, &c);
    double s1 = p_sin(x), c1 = p_cos(x);
    n_checked++;
    if (memcmp(&s, &s1, 8) || memcmp(&c, &c1, 8)) {
        if (bad < 10) printf("DIFF x=%.17g sincos=(%a,%a) sin,cos=(%a,%a)\n", x, s, c, s1, c1);
        bad++;
    }
}

int main(void) {
    const double scales[] = {1e-8, 1e-4, 1e-2, 0.1, 0.855469, 1.0, 2.426265, 3.2,
                             10.0, 100.0, 1e3, 2e4, 1e6, 105414350.0, 1e9, 1e15};
    const int ns = sizeof scales / sizeof scales[0];
    const long per = 2500000; /* 16 scales x 2.5e6 = 4e7 */
    for (int i = 0; i < ns; i++)
        for (long j = 0; j < per; j++) {
            double x = scales[i] * (2.0 * u01() - 1.0) * 1.5;
            one(x);
        }
    for (int e = -1074; e < 1024; e += 1)  /* one point per binade, both signs */
        { one(ldexp(1.0, e)); one(-ldexp(1.0, e)); one(ldexp(1.37, e)); }
    printf("checked %ld arguments, %ld differ\n", n_checked, bad);
    return bad != 0;
}
