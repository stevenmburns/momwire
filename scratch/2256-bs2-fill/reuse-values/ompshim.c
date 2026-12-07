// momwire#2256: LD_PRELOAD shim timing every OpenMP parallel region of a
// process, per outlined function: wall (master), per-thread time inside the
// outlined body, and the part of that spent in in-region barriers.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <omp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef void (*fn_t)(void *);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
#define MAXT 64
struct ctx { fn_t fn; void *data; double body[MAXT]; double bar[MAXT]; };
static __thread double tls_bar = 0;
static __thread int tls_in = 0;
static void tramp(void *p) {
  struct ctx *c = p; int t = omp_get_thread_num();
  double b0 = tls_bar; tls_in++;
  double s = now(); c->fn(c->data); double e = now();
  tls_in--;
  if (t < MAXT) { c->body[t] = e - s; c->bar[t] = tls_bar - b0; }
}
#define NS 4096
struct stat { void *fn; long calls; double wall, nwall, body, bar, maxmean, nthr; };
static struct stat tab[NS];
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static double t_first = 0, t_last = 0, t_regions = 0;
/* momwire#2256 reuse_values: a phase the instrumented build opens around the
   function (ompshim_phase), and the top-level regions inside it. */
static int ph_on = 0; static double ph_t0 = 0, ph_wall = 0, ph_rwall = 0, ph_rbusy = 0; static long ph_calls = 0, ph_regions = 0;
void ompshim_phase(int on) {
  double t = now();
  if (on) { ph_on = 1; ph_t0 = t; ph_calls++; } else { ph_on = 0; ph_wall += t - ph_t0; }
}
static void rec(fn_t fn, struct ctx *c, int n, double t0, double t1) {
  pthread_mutex_lock(&mu);
  if (t_first == 0) t_first = t0; t_last = t1; t_regions += t1 - t0;
  size_t h = ((size_t)fn >> 4) % NS;
  while (tab[h].fn && tab[h].fn != (void*)fn) h = (h + 1) % NS;
  struct stat *s = &tab[h]; s->fn = (void*)fn; s->calls++;
  double w = t1 - t0; s->wall += w; s->nwall += n * w; s->nthr += n;
  double mx = 0, sum = 0;
  for (int i = 0; i < n && i < MAXT; i++) { s->body += c->body[i]; s->bar += c->bar[i]; double b = c->body[i] - c->bar[i]; sum += b; if (b > mx) mx = b; }
  s->maxmean += mx - sum / n;
  if (ph_on) { ph_rwall += w; ph_rbusy += sum; ph_regions++; }
  pthread_mutex_unlock(&mu);
}
static int nthreads_of(unsigned req) { return req ? (int)req : omp_get_max_threads(); }
#define WRAP_PAR(NAME, PARAMS, ARGS) \
void NAME PARAMS { \
  static void (*real) PARAMS; if (!real) real = dlsym(RTLD_NEXT, #NAME); \
  if (tls_in) { real ARGS; return; } \
  struct ctx c; memset(&c, 0, sizeof c); c.fn = fn; c.data = data; fn_t ofn = fn; fn = tramp; data = &c; \
  int n = nthreads_of(num_threads); double t0 = now(); real ARGS; double t1 = now(); \
  if (n > omp_get_max_threads()) n = omp_get_max_threads(); rec(ofn, &c, n, t0, t1); }
WRAP_PAR(GOMP_parallel, (fn_t fn, void *data, unsigned num_threads, unsigned flags), (fn, data, num_threads, flags))
WRAP_PAR(GOMP_parallel_loop_dynamic, (fn_t fn, void *data, unsigned num_threads, long start, long end, long incr, long chunk, unsigned flags), (fn, data, num_threads, start, end, incr, chunk, flags))
WRAP_PAR(GOMP_parallel_loop_nonmonotonic_dynamic, (fn_t fn, void *data, unsigned num_threads, long start, long end, long incr, long chunk, unsigned flags), (fn, data, num_threads, start, end, incr, chunk, flags))
WRAP_PAR(GOMP_parallel_loop_guided, (fn_t fn, void *data, unsigned num_threads, long start, long end, long incr, long chunk, unsigned flags), (fn, data, num_threads, start, end, incr, chunk, flags))
WRAP_PAR(GOMP_parallel_loop_nonmonotonic_guided, (fn_t fn, void *data, unsigned num_threads, long start, long end, long incr, long chunk, unsigned flags), (fn, data, num_threads, start, end, incr, chunk, flags))
WRAP_PAR(GOMP_parallel_loop_static, (fn_t fn, void *data, unsigned num_threads, long start, long end, long incr, long chunk, unsigned flags), (fn, data, num_threads, start, end, incr, chunk, flags))
WRAP_PAR(GOMP_parallel_loop_runtime, (fn_t fn, void *data, unsigned num_threads, long start, long end, long incr, unsigned flags), (fn, data, num_threads, start, end, incr, flags))
#define WRAP_BAR(NAME) \
void NAME(void) { static void (*real)(void); if (!real) real = dlsym(RTLD_NEXT, #NAME); \
  double s = now(); real(); tls_bar += now() - s; }
WRAP_BAR(GOMP_barrier)
WRAP_BAR(GOMP_loop_end)
WRAP_BAR(GOMP_sections_end)
__attribute__((destructor)) static void dump(void) {
  const char *o = getenv("BAL_OUT"); if (!o) return;
  FILE *f = fopen(o, "w"); if (!f) return;
  fprintf(f, "# span_s=%.6f regions_wall_s=%.6f\n", t_last - t_first, t_regions);
  fprintf(f, "# phase calls=%ld wall_ms=%.3f regions=%ld region_wall_ms=%.3f region_busy_ms=%.3f\n", ph_calls, 1e3*ph_wall, ph_regions, 1e3*ph_rwall, 1e3*ph_rbusy);
  fprintf(f, "# off calls wall_ms nwall_ms body_ms inbar_ms maxmean_ms sname\n");
  for (int i = 0; i < NS; i++) if (tab[i].fn) {
    Dl_info di; memset(&di, 0, sizeof di); dladdr(tab[i].fn, &di);
    fprintf(f, "%#lx %ld %.3f %.3f %.3f %.3f %.3f %s %s\n", (unsigned long)((char*)tab[i].fn - (char*)di.dli_fbase), tab[i].calls,
      1e3*tab[i].wall, 1e3*tab[i].nwall, 1e3*tab[i].body, 1e3*tab[i].bar, 1e3*tab[i].maxmean, di.dli_fname ? di.dli_fname : "?", di.dli_sname ? di.dli_sname : "-");
  }
  fclose(f);
}
