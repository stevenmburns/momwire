/*
 * momwire-nec5[-<basis>] / momwire-nec42[-<basis>] -- the Windows drop-in's
 * launcher, the engine at native launch speed.
 *
 * momwire#718 phase 3.  EZNEC Pro+ v7 launches its external NEC-5 console
 * engine once per calculation as `engine.exe <deck> <printout>`, and the
 * frozen Python one-shot pays ~1 s of interpreter and NumPy import on every
 * launch against a licensed engine that launches in 18-37 ms.  This program
 * is that same argv contract with the import deleted: forward the deck bytes
 * to the resident daemon over the phase-2 wire protocol (spawning it when
 * nobody is listening) and write the answered bytes to the printout path.
 *
 * The shell's three rules bind this client exactly as they bind the engine:
 *
 *   1. exit 0 always -- the exit code is not a channel EZNEC reads;
 *   2. always write the printout -- the file is the only channel there is;
 *   3. read stdin only when the command line is empty -- EZNEC and SimNEC
 *      always pass two paths, and 4nec2 runs its engine as
 *      `ENGINE.exe < nec2d.tmp`, the two paths on stdin (momwire#1488).
 *
 * SimNEC's streaming call, `- -`, is the exception to all three: stdin and
 * stdout ARE its channels, so the engine runs on this process's own, and
 * its exit status is this one's (`streamed`, momwire 0.79.2).
 *
 * THE 4NEC2 FRONT END (momwire#1488).  With no arguments and stdin not a
 * terminal, under either slot's name (the NEC-4.2 one since momwire#1592:
 * 4nec2 drives its NEC-4.2 engine the same way), the first two lines of
 * stdin are the deck
 * and printout paths (surrounding whitespace, CR included, stripped;
 * relative paths resolve against the working directory).  4nec2's deck ends
 * without EN, so a run whose paths came from stdin tells the engine so:
 * EN_OPTIONAL_REQUEST ahead of the deck on the wire, EN_OPTIONAL_FLAG on the
 * one-shot rung's command line.  And a deck whose GE card asks for a `.GMO`
 * geometry file (`GE 0 0 1`) gets the file back framed AHEAD of the
 * printout -- GMO_FRAME_START, the file, GMO_FRAME_END, then the printout --
 * which this launcher writes to `<printout stem>.GMO`.  An answer without
 * the frame is the printout alone, byte for byte what it always was.
 * `momwire_serve_client` owns these constants and the stem rule in Python;
 * the tests hold this copy to it.
 *
 * THE WIRE PROTOCOL (momwire.eznec._resident, pinned by
 * tests/test_serve_resident.py): connect, send DECK_FRAME_TAG, the deck's
 * length and the deck bytes verbatim, read to EOF.  The length is the deck's
 * frame and the server's close is the answer's; the write side is never shut
 * down, because macOS can lose that EOF (momwire#1822).  There is no other
 * framing of our own.  The server transcodes (latin-1, CRLF),
 * so what comes back IS the file -- this client never inspects or decodes
 * anything, and an EMPTY answer is a server that died mid-solve, never a
 * printout.
 *
 * THE LADDER, designed in from the start so the worst case of the feature is
 * "as slow as today" and never "the engine is broken":
 *
 *   1. a warm daemon answers -- milliseconds;
 *   2. nobody listening -- spawn `momwire-engine --serve` under the
 *      lock and poll-connect while it pays the cold import once;
 *   3. the resident path fails ANYWHERE (spawn, timeout, socket death, an
 *      empty answer) -- run `momwire-engine` as a one-shot child,
 *      which is correct at today's speed;
 *   4. even that fails -- write a printout carrying a named NEC ERROR line,
 *      and still exit 0.
 *
 * C rather than a fifth frozen Python stub because rung 1 is the whole point:
 * a ~9.5 MB PyInstaller stub per variant spends the launch it exists to save.
 * One source, two toolchains -- cc on POSIX, cl.exe on windows-latest -- and
 * the per-OS spellings below are of ONE property each, never of two designs.
 */

#ifndef _WIN32
#define _DEFAULT_SOURCE 1
#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
/* Darwin reads a bare _POSIX_C_SOURCE as "POSIX and nothing besides", and
 * hides the BSD names this client is built out of: INADDR_LOOPBACK from
 * <netinet/in.h> and flock/LOCK_EX/LOCK_UN from <sys/file.h>, ten -Werror
 * errors deep in a file that compiles clean on glibc. _DARWIN_C_SOURCE is
 * that platform's spelling of what _DEFAULT_SOURCE already says to glibc --
 * one property, two spellings, which is the rule this header block follows
 * everywhere else. (momwire#748) */
#define _DARWIN_C_SOURCE 1
#endif
#endif

#ifdef _WIN32
#define _CRT_SECURE_NO_WARNINGS 1
#define WIN32_LEAN_AND_MEAN 1
#include <fcntl.h>
#include <io.h>
#include <winsock2.h>
#include <ws2tcpip.h>
#include <afunix.h>
#include <windows.h>
typedef SOCKET sock_t;
typedef int sock_len_t;
typedef HANDLE proc_t;
typedef HANDLE lock_t;
#define BAD_SOCK INVALID_SOCKET
#define NO_PROC ((HANDLE)NULL)
#define NO_LOCK INVALID_HANDLE_VALUE
#define DIR_SEP '\\'
#define EXE_SUFFIX ".exe"
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
typedef int sock_t;
typedef socklen_t sock_len_t;
typedef pid_t proc_t;
typedef int lock_t;
#define BAD_SOCK (-1)
#define NO_PROC ((pid_t)-1)
#define NO_LOCK (-1)
#define DIR_SEP '/'
#define EXE_SUFFIX ""
#endif

#include <errno.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The distribution version the key is scoped by, injected by the build
 * script so this file has no second source of truth for it.  Stringified
 * rather than formatted with %d because the key must carry the version's own
 * TEXT: `importlib.metadata.version("momwire").split(".")[:2]` is what the
 * Python side hashes, and "09" is not 9. */
#ifndef MOMWIRE_VERSION_MAJOR
#define MOMWIRE_VERSION_MAJOR 0
#endif
#ifndef MOMWIRE_VERSION_MINOR
#define MOMWIRE_VERSION_MINOR 0
#endif
/* The third component, for the `-version` line's full version only
 * (momwire#1606); the key above stays major.minor, as the Python side's. */
#ifndef MOMWIRE_VERSION_PATCH
#define MOMWIRE_VERSION_PATCH 0
#endif
#define MW_STR2(x) #x
#define MW_STR(x) MW_STR2(x)
#define ENGINE_TAG "eznec." MW_STR(MOMWIRE_VERSION_MAJOR) "." MW_STR(MOMWIRE_VERSION_MINOR)

/* momwire#528/#643: the basis rides on this program's own filename, and the
 * `client` segment itself selects nothing -- `momwire_serve_client
 * .filename_basis`'s rule, which a COPY of that client is held to as well. */
#define FILENAME_MARKER "eznec-"
#define CLIENT_SEGMENT "client"

/* momwire#1239: SimNEC picks the deck syntax from a substring of the engine
 * path (`nec2c`, then `nec5`), so its NEC-5 slot needs a name carrying
 * `nec5` and not `eznec`: `momwire-nec5[-<basis>]`.  The fallback marker when
 * `eznec-` is absent, with no consumed segment -- the Python client's
 * `_NEC5_MARKER` rule, spelt again here for the copy that drifts. */
#define NEC5_MARKER "nec5-"

/* momwire#1295: a name carrying `nec4` answers EZNEC's External NEC-4.2
 * slot.  Read FIRST and alone -- the slot is the engine's identity, and the
 * basis then rides past the marker only -- by the rule
 * `momwire_serve_client.filename_nec4` spells, copied here whole.  The
 * marker is `nec42` when the name carries it (momwire#1443: the shipped
 * `momwire-nec42[-<basis>]`, which SimNEC recognises by `nec42`), else
 * `nec4`, so a renamed copy carrying only `nec4` reads as it always has. */
#define NEC4_MARKER "nec4"
#define NEC42_MARKER "nec42"
#define NEC4_KEY_ELEMENT "dialect=nec4"

/* momwire#2059: a name carrying `nec2c` is the NEC-2 engine,
 * `momwire-nec2c[-<basis>]`, and that is another PROTOCOL as well as another
 * dialect -- nec2c's command line and SimNEC's portal: decks on stdin,
 * printouts on stdout, NX framing, the `-version` probe -- which the resident
 * daemon does not speak.  So such a launcher is a pass-through: the engine
 * runs on this process's own stdin and stdout with this launcher's whole
 * argv, behind PROGRAM_FLAG and this launcher's name, and answers through
 * `momwire.dropin.nec2c.main`, which reads the basis past `nec2c-` and the
 * `-version` line off that name as the pip launcher does.  Read FIRST, before
 * every other marker, in SimNEC's own order (`nec2c`, then `nec5`,
 * momwire#1239): before this a copy named for nec2c served NEC-5 silently.
 * PROGRAM_FLAG is entry.py's, spelt again here.  A name carrying `nec2d` is
 * the same engine printing LLNL's NEC-2D layout for 4nec2 (momwire#2138), so
 * it is a NEC-2 name here too: the engine reads the layout off the name. */
#define NEC2C_MARKER "nec2c"
#define NEC2D_MARKER "nec2d"
#define PROGRAM_FLAG "--program"

/* The `-version` line (momwire#1606), `momwire_serve_client.version_line`'s:
 * the slot's dialect, this launcher's name, its interface modes and the full
 * version, e.g. `NEC42 momwire-nec42-sinusoidal [sb] 0.82.0`.  The dialect
 * leads because deployed SimNEC builds take the engine number from the
 * line's first digit.  `print_version_line` assembles it. */
#define VERSION_FULL MW_STR(MOMWIRE_VERSION_MAJOR) "." MW_STR(MOMWIRE_VERSION_MINOR) "." MW_STR(MOMWIRE_VERSION_PATCH)
#define LAUNCHER_MODES "sb"

/* The one spawn target a deployed bundle has: there is no system Python on a
 * user's box, so the daemon is the bundle's own frozen exe (#718 D3).  The
 * name carries no basis marker, so it selects the default basis and
 * `--basis` is the only thing that moves it.  `momwire-eznec-engine` until
 * momwire#1583 (0.80.0). */
#define ENGINE_NAME "momwire-engine" EXE_SUFFIX

/* One warm server per formulation per install, and the idle policy is part
 * of that identity -- so the number below is not a tunable, it is a hash
 * input whose TEXT must equal `repr(900.0)` on the Python side. */
#define IDLE_TIMEOUT_REPR "900.0"

/* How long a client waits for a server it spawned: the wait IS the cold
 * NumPy import, the thing the whole split exists to pay once, on a box that
 * may already be solving.  Generous, and bounded only so a wedged spawn
 * reaches rung 3 instead of hanging EZNEC forever. */
#define SPAWN_TIMEOUT 120.0
#define POLL_MIN_MS 5
#define POLL_MAX_MS 50

/* Rung 3 is a whole cold solve, not a launch. */
#define ONE_SHOT_TIMEOUT 600.0

/* momwire#1822: how long a warm answer may stay silent before the launcher
 * gives up on it -- a reply lost between server and client must not hang
 * EZNEC or SimNEC forever.  The server writes the answer when the solve is
 * done, so this bounds a served solve: three times the bound rung 3 already
 * puts on a cold one, so it never cuts a solve the fallback could finish.
 * On expiry the ladder goes on to rung 3.  MOMWIRE_SERVE_RECV_TIMEOUT
 * (seconds, above zero) moves it; `momwire_serve_client.recv_timeout` is
 * the same rule. */
#define RECV_TIMEOUT 1800.0
#define RECV_TIMEOUT_ENV "MOMWIRE_SERVE_RECV_TIMEOUT"

#define RECV_CHUNK 65536
#define PATH_CAP 4096
#define REASON_CAP 200

/* EZNEC's own fault paths print these and write nothing (there is no output
 * path to write to) -- captured behavior, the same strings as the shell's. */
#define ARGUMENT_ERROR_INPUT "UNABLE TO OPEN FILE"
#define ARGUMENT_ERROR_OUTPUT "UNABLE TO OPEN SECOND FILE"

/* The 4nec2 front end's wire additions (momwire#1488), as
 * `momwire_serve_client` spells them.  Lengths are explicit because every
 * one of them starts with NUL. */
static const char EN_OPTIONAL_REQUEST[] = "\0EN-OPTIONAL\n";
#define EN_OPTIONAL_REQUEST_LEN (sizeof EN_OPTIONAL_REQUEST - 1)
/* momwire#1822: the deck's frame is its length -- DECK_FRAME_TAG, a space,
 * the byte count, "\n", then the bytes -- and the write side is never
 * half-closed, because macOS can lose the EOF of a shutdown() that races the
 * server's recv().  `momwire_serve_client.deck_frame` spells it; WIRE_KEY_ELEMENT
 * is hashed into the key so this launcher never reaches a server of the same
 * version that still reads a deck to EOF. */
static const char DECK_FRAME_TAG[] = "\0DECK";
#define DECK_FRAME_TAG_LEN (sizeof DECK_FRAME_TAG - 1)
#define WIRE_KEY_ELEMENT "wire=deck-length"
static const char GMO_FRAME_START[] = "\0GMO\r\n";
#define GMO_FRAME_START_LEN (sizeof GMO_FRAME_START - 1)
static const char GMO_FRAME_END[] = "\0\r\n";
#define GMO_FRAME_END_LEN (sizeof GMO_FRAME_END - 1)
#define GMO_SUFFIX ".GMO"
#define EN_OPTIONAL_FLAG "--en-optional"
/* The deck's advisories on this launcher's stderr (momwire#1673 reversed),
 * in the mode MOMWIRE_ADVISORIES names (momwire#2119; off by default):
 * `momwire_serve_client`'s ADVISORIES_* constants.  The request, the head,
 * the mode and a newline, rides ahead of EN_OPTIONAL_REQUEST and is not sent
 * at all when off; the frame comes back ahead of the `.GMO` frame, the
 * server has already held it to one process's cap, and it is written under
 * the divider naming the deck when it holds an advisory.  The two word
 * tables are `_ADVISORIES_WORDS`' (anything else is off); keep the
 * brace-per-line shape, the test reads it. */
#define ADVISORIES_ENV "MOMWIRE_ADVISORIES"
static const char ADVISORIES_REQUEST[] = "\0ADVISORIES ";
#define ADVISORIES_REQUEST_LEN (sizeof ADVISORIES_REQUEST - 1)
static const char ADVISORIES_FRAME_START[] = "\0ADVISORIES\r\n";
#define ADVISORIES_FRAME_START_LEN (sizeof ADVISORIES_FRAME_START - 1)
static const char ADVISORIES_FRAME_END[] = "\0\r\n";
#define ADVISORIES_FRAME_END_LEN (sizeof ADVISORIES_FRAME_END - 1)
#define ADVISORIES_KEY_ELEMENT "advisories=modes"
#define ADVISORIES_DIVIDER_HEAD "momwire: advisories for "
#define ADVISORIES_LABEL_ROOM 200
static const char ADVISORIES_CAPPED[] =
    "momwire: further advisories not shown (one process writes at most 3072 "
    "bytes of them); MOMWIRE_ADVISORIES=off turns them off\r\n";
#define ADVISORIES_CAPPED_LEN (sizeof ADVISORIES_CAPPED - 1)
static const char *const ADVISORIES_DECK[] = {
    "1",
    "deck",
    "on",
    "stderr",
    "true",
    "yes",
};
static const char *const ADVISORIES_ALL[] = {
    "all",
};
/* MOMWIRE_TIMES, the per-stage timing switch (momwire#2168, momwire#1591):
 * `momwire_serve_client`'s TIMES_* constants.  Set to anything but the
 * TIMES_OFF words (stripped, any case), the request rides ahead of
 * everything else, the ADVISORIES request included; the engine answers its
 * `times:` line in a frame ahead of everything else in the answer, and this
 * launcher writes that line to stderr as `momwire_eznec_client._report_times`
 * does -- route `resident`, the engine's cells, `write` grown by this
 * launcher's own printout write, `total` its whole wall time.  Keep the
 * brace-per-line shapes: the test reads them. */
#define TIMES_ENV "MOMWIRE_TIMES"
#define TIMES_ROUTE "resident"
static const char TIMES_REQUEST[] = "\0TIMES\n";
#define TIMES_REQUEST_LEN (sizeof TIMES_REQUEST - 1)
static const char TIMES_FRAME_START[] = "\0TIMES\r\n";
#define TIMES_FRAME_START_LEN (sizeof TIMES_FRAME_START - 1)
static const char TIMES_FRAME_END[] = "\0\r\n";
#define TIMES_FRAME_END_LEN (sizeof TIMES_FRAME_END - 1)
static const char *const TIMES_OFF[] = {
    "",
    "0",
    "false",
    "no",
    "off",
};
static const char *const TIMES_CELLS[] = {
    "start",
    "load",
    "seam",
    "ground",
    "fill",
    "factor",
    "rp",
    "near",
    "run",
    "printout",
    "write",
};
static const char *const TIMES_GROUND[] = {
    "built",
    "disk",
    "blended",
};
#define TIMES_LINE_CAP 4096

#define TRANSPORT_ENV "MOMWIRE_SERVE_TRANSPORT"
#define UNIX_SUFFIX ".sock"
#define TCP_SUFFIX ".port"

/* momwire#1979: the environment the engine reads and a spawned server
 * inherits, so identity -- `momwire_serve_client`'s junction_rule_identity,
 * feature_identity and thread_identity, spelt again here because this
 * program cannot import it.  These tables are COPIES of that module's
 * JUNCTION_RULE_ENV, FEATURE_ENV_PREFIX, FEATURE_ALIASES, FEATURE_DEFAULT_ON,
 * FEATURE_PRAGMA, FEATURE_RETIRED, _FEATURE_ON and THREAD_ENVS (which tests/test_features_registry.py holds
 * equal to the registry); tests/test_eznec_client_c.py holds each copy equal
 * to its original, and the elements built from them equal Python's over a
 * table of environments.  Keep the brace-per-line shapes: the test reads
 * them. */
#define JUNCTION_RULE_ENV "MOMWIRE_JUNCTION_RULE"
#define FEATURE_ENV_PREFIX "MOMWIRE_X_"
static const char *const FEATURE_ALIASES[][2] = {
    {"MOMWIRE_EXACT_KERNEL_SERIES", "exact_kernel_series"},
    {"MOMWIRE_RAZOR_CXX", "razor_cxx"},
};
static const char *const FEATURE_DEFAULT_ON[] = {
    "factored_columns",
    "height_sheet_recal",
    "kcl_nullspace",
    "crossing_above_rule",
    "crossing_cheb",
    "bend_exact_kernel",
};
static const char *const FEATURE_PRAGMA[] = {
    "pair_reuse",
    "rotational_symmetry",
};
/* A retired feature (`_features.RETIRED`) keys nothing: the engine accepts
 * its variable and answers as it would unset. */
static const char *const FEATURE_RETIRED[] = {
    "crossing_table",
};
static const char *const FEATURE_ON[] = {
    "1",
    "on",
    "true",
    "yes",
};
static const char *const THREAD_ENVS[] = {
    "MOMWIRE_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
};
/* momwire#1536: the AVX-512 pin's variables, `momwire_serve_client
 * .CPU_PIN_ENVS` -- identity as `cpu_pin_identity` spells it, verbatim and
 * an empty value included.  This launcher pins nothing itself (the frozen
 * engine pins in entry.py), so these are the user's own. */
static const char *const CPU_PIN_ENVS[] = {
    "NPY_DISABLE_CPU_FEATURES",
    "NPY_ENABLE_CPU_FEATURES",
    "OPENBLAS_CORETYPE",
};
#define COUNT_OF(a) (sizeof(a) / sizeof((a)[0]))

/* The test-only probe: `<launcher> -key-elements` writes the elements the
 * server key hashes, each followed by NUL, to stdout and exits 0 with no
 * daemon involved.  It is how the tests hold this key's elements equal to
 * Python's; nothing a host sends spells it. */
#define KEY_ELEMENTS_FLAG "-key-elements"

/* --------------------------------------------------------------------------
 * the reason
 *
 * Rung 4 is the only place a failure is ever spoken, so every rung records
 * WHY in one place and the last writer wins -- the reason a user needs is
 * the one that stopped the last rung that could still have worked.
 * ------------------------------------------------------------------------*/

static char g_reason[REASON_CAP] = "no reason recorded";

static void note(const char *fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    vsnprintf(g_reason, sizeof g_reason, fmt, args);
    va_end(args);
}

static const char *os_error(void)
{
#ifdef _WIN32
    static char text[64];
    snprintf(text, sizeof text, "win32 error %lu", (unsigned long)GetLastError());
    return text;
#else
    return strerror(errno);
#endif
}

/* --------------------------------------------------------------------------
 * SHA-256 (public domain, FIPS 180-4)
 *
 * Vendored rather than linked: this program's reason to exist is that it
 * starts in single-digit milliseconds and depends on nothing, and the hash
 * is used for exactly one thing -- a 16-hex name short enough to fit in
 * sun_path with a directory in front of it.
 * ------------------------------------------------------------------------*/

typedef struct {
    uint32_t state[8];
    uint64_t bits;
    unsigned char block[64];
    size_t fill;
} sha256_t;

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
    0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
    0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
    0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

#define ROR32(x, n) (((x) >> (n)) | ((x) << (32 - (n))))

static void sha256_compress(sha256_t *h, const unsigned char *p)
{
    uint32_t w[64];
    uint32_t a, b, c, d, e, f, g, s;
    int i;

    for (i = 0; i < 16; i++) {
        w[i] = ((uint32_t)p[i * 4] << 24) | ((uint32_t)p[i * 4 + 1] << 16) |
               ((uint32_t)p[i * 4 + 2] << 8) | (uint32_t)p[i * 4 + 3];
    }
    for (i = 16; i < 64; i++) {
        uint32_t s0 = ROR32(w[i - 15], 7) ^ ROR32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = ROR32(w[i - 2], 17) ^ ROR32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    a = h->state[0];
    b = h->state[1];
    c = h->state[2];
    d = h->state[3];
    e = h->state[4];
    f = h->state[5];
    g = h->state[6];
    s = h->state[7];

    for (i = 0; i < 64; i++) {
        uint32_t t1 = s + (ROR32(e, 6) ^ ROR32(e, 11) ^ ROR32(e, 25)) +
                      ((e & f) ^ (~e & g)) + SHA256_K[i] + w[i];
        uint32_t t2 = (ROR32(a, 2) ^ ROR32(a, 13) ^ ROR32(a, 22)) +
                      ((a & b) ^ (a & c) ^ (b & c));
        s = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    h->state[0] += a;
    h->state[1] += b;
    h->state[2] += c;
    h->state[3] += d;
    h->state[4] += e;
    h->state[5] += f;
    h->state[6] += g;
    h->state[7] += s;
}

static void sha256_init(sha256_t *h)
{
    h->state[0] = 0x6a09e667u;
    h->state[1] = 0xbb67ae85u;
    h->state[2] = 0x3c6ef372u;
    h->state[3] = 0xa54ff53au;
    h->state[4] = 0x510e527fu;
    h->state[5] = 0x9b05688cu;
    h->state[6] = 0x1f83d9abu;
    h->state[7] = 0x5be0cd19u;
    h->bits = 0;
    h->fill = 0;
}

static void sha256_update(sha256_t *h, const void *data, size_t len)
{
    const unsigned char *p = (const unsigned char *)data;
    h->bits += (uint64_t)len * 8u;
    while (len > 0) {
        size_t room = 64 - h->fill;
        size_t take = len < room ? len : room;
        memcpy(h->block + h->fill, p, take);
        h->fill += take;
        p += take;
        len -= take;
        if (h->fill == 64) {
            sha256_compress(h, h->block);
            h->fill = 0;
        }
    }
}

static void sha256_final(sha256_t *h, unsigned char out[32])
{
    uint64_t bits = h->bits;
    int i;

    h->block[h->fill++] = 0x80;
    if (h->fill > 56) {
        memset(h->block + h->fill, 0, 64 - h->fill);
        sha256_compress(h, h->block);
        h->fill = 0;
    }
    memset(h->block + h->fill, 0, 56 - h->fill);
    for (i = 0; i < 8; i++) {
        h->block[56 + i] = (unsigned char)(bits >> (56 - 8 * i));
    }
    sha256_compress(h, h->block);
    for (i = 0; i < 8; i++) {
        out[i * 4] = (unsigned char)(h->state[i] >> 24);
        out[i * 4 + 1] = (unsigned char)(h->state[i] >> 16);
        out[i * 4 + 2] = (unsigned char)(h->state[i] >> 8);
        out[i * 4 + 3] = (unsigned char)h->state[i];
    }
}

/* --------------------------------------------------------------------------
 * growable bytes
 * ------------------------------------------------------------------------*/

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} buf_t;

static int buf_room(buf_t *b, size_t extra)
{
    size_t want = b->len + extra;
    char *grown;
    if (want <= b->cap) {
        return 0;
    }
    if (want < 4096) {
        want = 4096;
    }
    if (want < b->cap * 2) {
        want = b->cap * 2;
    }
    grown = (char *)realloc(b->data, want);
    if (grown == NULL) {
        return -1;
    }
    b->data = grown;
    b->cap = want;
    return 0;
}

static int buf_add(buf_t *b, const void *data, size_t len)
{
    if (buf_room(b, len) != 0) {
        return -1;
    }
    memcpy(b->data + b->len, data, len);
    b->len += len;
    return 0;
}

static void buf_free(buf_t *b)
{
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

/* --------------------------------------------------------------------------
 * small platform spellings
 * ------------------------------------------------------------------------*/

static double now_seconds(void)
{
#ifdef _WIN32
    return (double)GetTickCount64() / 1000.0;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
#endif
}

/* The clock a `times:` line is measured on.  GetTickCount64 steps in ~16 ms,
 * coarser than the cells it would time, so Windows reads the performance
 * counter (Python's perf_counter there); CLOCK_MONOTONIC is already fine. */
static double precise_seconds(void)
{
#ifdef _WIN32
    LARGE_INTEGER frequency;
    LARGE_INTEGER count;
    if (!QueryPerformanceFrequency(&frequency) || frequency.QuadPart == 0 ||
        !QueryPerformanceCounter(&count)) {
        return now_seconds();
    }
    return (double)count.QuadPart / (double)frequency.QuadPart;
#else
    return now_seconds();
#endif
}

static void sleep_ms(unsigned ms)
{
#ifdef _WIN32
    Sleep(ms);
#else
    struct timespec ts;
    ts.tv_sec = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)(ms % 1000u) * 1000000L;
    nanosleep(&ts, NULL);
#endif
}

static int copy_str(char *out, size_t cap, const char *src)
{
    size_t len = strlen(src);
    if (len + 1 > cap) {
        return -1;
    }
    memcpy(out, src, len + 1);
    return 0;
}

static int is_sep(char c)
{
#ifdef _WIN32
    return c == '/' || c == '\\';
#else
    return c == '/';
#endif
}

static int is_dir(const char *path)
{
#ifdef _WIN32
    DWORD attrs = GetFileAttributesA(path);
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat info;
    return stat(path, &info) == 0 && S_ISDIR(info.st_mode);
#endif
}

static int file_exists(const char *path)
{
#ifdef _WIN32
    return GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES;
#else
    struct stat info;
    return stat(path, &info) == 0;
#endif
}

static void remove_file(const char *path)
{
#ifdef _WIN32
    DeleteFileA(path);
#else
    unlink(path);
#endif
}

/* 0700 where the OS has modes: the runtime directory holds sockets, and a
 * socket in a world-writable directory is a socket anyone can pre-empt. */
static int make_one_dir(const char *path)
{
#ifdef _WIN32
    if (CreateDirectoryA(path, NULL)) {
        return 0;
    }
    return GetLastError() == ERROR_ALREADY_EXISTS ? 0 : -1;
#else
    if (mkdir(path, 0700) == 0) {
        return 0;
    }
    return errno == EEXIST ? 0 : -1;
#endif
}

/* `os.makedirs(..., exist_ok=True)`: the override may name a directory whose
 * parent does not exist yet, and refusing that would be a rung-3 fallback
 * over a typo the user could not see. */
static int make_dirs(const char *path)
{
    char work[PATH_CAP];
    size_t i;

    if (copy_str(work, sizeof work, path) != 0) {
        return -1;
    }
    for (i = 1; work[i] != '\0'; i++) {
        if (!is_sep(work[i])) {
            continue;
        }
        work[i] = '\0';
        if (work[0] != '\0' && !(i == 2 && work[1] == ':')) {
            make_one_dir(work);
        }
        work[i] = path[i];
    }
    if (make_one_dir(work) != 0 && !is_dir(work)) {
        return -1;
    }
    return 0;
}

static int join_path(char *out, size_t cap, const char *dir, const char *leaf)
{
    int written = snprintf(out, cap, "%s%c%s", dir, DIR_SEP, leaf);
    return (written < 0 || (size_t)written >= cap) ? -1 : 0;
}

/* The absolute path a name resolves to.  Two clients of one bundle must
 * agree on it byte for byte -- it is a hash input (#718 D2) -- and an
 * unresolvable name (no engine at all) keeps its spelling rather than
 * failing here, so the key still exists and the ladder is what refuses. */
static void resolve_path(const char *path, char *out, size_t cap)
{
#ifdef _WIN32
    DWORD written = GetFullPathNameA(path, (DWORD)cap, out, NULL);
    if (written == 0 || written >= cap) {
        copy_str(out, cap, path);
    }
#else
    char *resolved = realpath(path, NULL);
    if (resolved == NULL) {
        copy_str(out, cap, path);
        return;
    }
    if (copy_str(out, cap, resolved) != 0) {
        copy_str(out, cap, path);
    }
    free(resolved);
#endif
}

/* --------------------------------------------------------------------------
 * identity: the name, the directory, the runtime directory, the key
 * ------------------------------------------------------------------------*/

/* `momwire_serve_client.filename_basis`, spelt in C for the same reason that
 * function exists at all: a COPY of the client is the thing that drifts, so
 * what it copies is the whole rule.  Everything after the marker names the
 * basis; the client's own `client` segment is swallowed when it is the whole
 * suffix and stripped when it leads one; and the EMPTY suffix of a name
 * ending at the marker travels as "" rather than as the default, because it
 * asked for a basis and named none -- that must reach the engine's refusal,
 * never round to bs2 silently (momwire#628's shape).
 *
 * Returns 1 when the name selected a basis (`out` may then be empty), 0 when
 * it named none.  ASCII lowering is the whole of the casefold here: the
 * names are ours and a Windows rename is the only thing that recases them.
 *
 * `*nec4` is set when the name carries NEC4_MARKER (momwire#1295).  Such a
 * name reads its basis past the marker alone -- NEC42_MARKER when it carries
 * that, else NEC4_MARKER (momwire#1443): nothing after it is the default,
 * `-<basis>` names one, and any other continuation (`nec42x`) is returned
 * whole so it reaches the engine's refusal by name. */
static int basis_of(const char *argv0, char *out, size_t cap, int *nec4)
{
    char name[PATH_CAP];
    const char *base = argv0;
    const char *marker;
    const char *suffix;
    size_t i, len;

    *nec4 = 0;
    /* Both separators on every platform: `filename_basis` normalises
     * backslashes before it splits, so a Windows-shaped argv[0] read on a
     * POSIX box names the same file. */
    for (i = 0; argv0[i] != '\0'; i++) {
        if (argv0[i] == '/' || argv0[i] == '\\') {
            base = argv0 + i + 1;
        }
    }
    if (copy_str(name, sizeof name, base) != 0) {
        return 0;
    }
    for (i = 0; name[i] != '\0'; i++) {
        if (name[i] >= 'A' && name[i] <= 'Z') {
            name[i] = (char)(name[i] - 'A' + 'a');
        }
    }
    len = strlen(name);
    if (len >= 4 && strcmp(name + len - 4, ".exe") == 0) {
        name[len - 4] = '\0';
    }

    marker = strstr(name, NEC42_MARKER);
    if (marker != NULL) {
        suffix = marker + strlen(NEC42_MARKER);
    } else {
        marker = strstr(name, NEC4_MARKER);
        suffix = marker != NULL ? marker + strlen(NEC4_MARKER) : NULL;
    }
    if (marker != NULL) {
        *nec4 = 1;
        if (suffix[0] == '\0') {
            out[0] = '\0';
            return 0;
        }
        if (suffix[0] == '-') {
            suffix++;
        }
        if (copy_str(out, cap, suffix) != 0) {
            out[0] = '\0';
        }
        return 1;
    }

    marker = strstr(name, FILENAME_MARKER);
    if (marker == NULL) {
        /* The nec5 family consumes no segment: everything after the marker
         * is the basis, as `filename_basis(prog, "nec5-")` reads it. */
        marker = strstr(name, NEC5_MARKER);
        if (marker == NULL) {
            out[0] = '\0';
            return 0;
        }
        if (copy_str(out, cap, marker + strlen(NEC5_MARKER)) != 0) {
            out[0] = '\0';
        }
        return 1;
    }
    suffix = marker + strlen(FILENAME_MARKER);
    if (strcmp(suffix, CLIENT_SEGMENT) == 0) {
        out[0] = '\0';
        return 0;
    }
    if (strncmp(suffix, CLIENT_SEGMENT "-", strlen(CLIENT_SEGMENT) + 1) == 0) {
        suffix += strlen(CLIENT_SEGMENT) + 1;
    }
    if (copy_str(out, cap, suffix) != 0) {
        out[0] = '\0';
        return 1;
    }
    return 1;
}

/* The bundle directory: the engine exe sits beside this client, always.
 * `argv[0]` is what names the BASIS (a copy is the whole point), but the OS's
 * own answer is what names the FILE, because a client invoked through PATH or
 * a shell alias has an argv[0] that is not a path at all. */
static void own_directory(const char *argv0, char *out, size_t cap)
{
    char self[PATH_CAP];
    size_t i, cut = 0;

    self[0] = '\0';
#ifdef _WIN32
    {
        DWORD written = GetModuleFileNameA(NULL, self, (DWORD)sizeof self);
        if (written == 0 || written >= sizeof self) {
            self[0] = '\0';
        }
    }
#else
    {
        ssize_t written = readlink("/proc/self/exe", self, sizeof self - 1);
        if (written > 0) {
            self[written] = '\0';
        } else {
            self[0] = '\0';
        }
    }
#endif
    if (self[0] == '\0' && copy_str(self, sizeof self, argv0) != 0) {
        copy_str(out, cap, ".");
        return;
    }
    for (i = 0; self[i] != '\0'; i++) {
        if (is_sep(self[i])) {
            cut = i;
        }
    }
    if (cut == 0) {
        copy_str(out, cap, ".");
        return;
    }
    self[cut] = '\0';
    if (copy_str(out, cap, self) != 0) {
        copy_str(out, cap, ".");
    }
}

static const char *temp_dir(void)
{
#ifdef _WIN32
    static char path[PATH_CAP];
    DWORD written = GetTempPathA((DWORD)sizeof path, path);
    if (written == 0 || written >= sizeof path) {
        return ".";
    }
    /* GetTempPathA always ends in a separator; the join adds its own. */
    while (written > 1 && is_sep(path[written - 1])) {
        path[--written] = '\0';
    }
    return path;
#else
    const char *names[3] = {"TMPDIR", "TEMP", "TMP"};
    int i;
    for (i = 0; i < 3; i++) {
        const char *value = getenv(names[i]);
        if (value != NULL && value[0] != '\0') {
            return value;
        }
    }
    return "/tmp";
#endif
}

/* `momwire_serve_client.runtime_dir`, name for name.  Only the NAME has to
 * match: the ownership audit and the 0700 repair stay on the daemon's side,
 * which is the process that binds.
 *
 * $XDG_RUNTIME_DIR first because it is the one directory the OS promises is
 * private to this user and cleaned at logout; %LOCALAPPDATA% is that OS's
 * spelling of the same promise; and the tmp fallbacks carry the uid (or the
 * username) for the reason the directory exists at all. */
static int runtime_dir(char *out, size_t cap)
{
    const char *override_dir = getenv("MOMWIRE_PORTAL_RUNTIME_DIR");
    char leaf[128];

    if (override_dir != NULL && override_dir[0] != '\0') {
        if (copy_str(out, cap, override_dir) != 0) {
            note("runtime directory name is too long");
            return -1;
        }
    } else {
#ifdef _WIN32
        const char *local = getenv("LOCALAPPDATA");
        if (local != NULL && local[0] != '\0' && is_dir(local)) {
            if (join_path(out, cap, local, "momwire-portal") != 0) {
                note("runtime directory name is too long");
                return -1;
            }
        } else {
            const char *user = getenv("USERNAME");
            char named[256];
            if (user == NULL || user[0] == '\0') {
                DWORD size = (DWORD)sizeof named;
                if (!GetUserNameA(named, &size)) {
                    copy_str(named, sizeof named, "unknown");
                }
                user = named;
            }
            snprintf(leaf, sizeof leaf, "momwire-portal-%s", user);
            if (join_path(out, cap, temp_dir(), leaf) != 0) {
                note("runtime directory name is too long");
                return -1;
            }
        }
#else
        const char *xdg = getenv("XDG_RUNTIME_DIR");
        if (xdg != NULL && xdg[0] != '\0' && is_dir(xdg)) {
            if (join_path(out, cap, xdg, "momwire-portal") != 0) {
                note("runtime directory name is too long");
                return -1;
            }
        } else {
            snprintf(leaf, sizeof leaf, "momwire-portal-%ld", (long)getuid());
            if (join_path(out, cap, temp_dir(), leaf) != 0) {
                note("runtime directory name is too long");
                return -1;
            }
        }
#endif
    }
    if (make_dirs(out) != 0) {
        note("cannot create %s: %s", out, os_error());
        return -1;
    }
    return 0;
}

/* #718 D2: the same shape as `momwire_eznec_client.config_key` -- momwire
 * version, engine identity, idle policy, basis -- keyed on the DAEMON EXE's
 * resolved path rather than on an interpreter this program does not have.
 * Parity with the Python dev client is explicitly not wanted: they run
 * different engines and must never share a warm server.  Two C clients of
 * ONE bundle do share, and that is what this key is for.
 *
 * momwire#733: a name that selected NO basis and a name that selected the
 * EMPTY suffix are different engines -- the first spawns the default, the
 * second spawns a per-deck refusal -- so hashing the bare suffix collided
 * them and whichever spawned first poisoned the other.  `named_basis` (not
 * `basis` alone) is therefore the thing hashed: `"default"` when the name
 * selected nothing, `"basis=" + basis` when it did (empty suffix included).
 * The two spellings can never collide, for any `basis` string, because only
 * the second one can ever begin with `"basis="`.
 *
 * momwire#1295: a NEC-4.2-slot name hashes NEC4_KEY_ELEMENT ahead of the
 * basis element, so its server is never a NEC-5 one; a NEC-5 name's key is
 * the key it always was.
 *
 * momwire#1979: then the environment a spawned server inherits, appended
 * exactly as the Python client appends it -- `env_elements` below -- and
 * nothing at all when none of it is set, so every such key is the key it
 * was.  The elements are built NUL-joined in `key_material` and hashed whole
 * in `config_key`, so what `-key-elements` prints IS what is hashed. */

#ifndef _WIN32
extern char **environ;
#endif

/* str.strip()'s ASCII whitespace -- \x1c..\x1f included, which isspace()
 * does not count. */
static int py_space(char c)
{
    return c == ' ' || (c >= '\t' && c <= '\r') || (c >= '\x1c' && c <= '\x1f');
}

static char ascii_lower(char c)
{
    return (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c;
}

/* An environment NAME comparison: case-blind on Windows, where the names are
 * (and Python's os.environ uppercases them), exact elsewhere. */
static int env_name_eq(const char *a, const char *b, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
#ifdef _WIN32
        if (ascii_lower(a[i]) != ascii_lower(b[i])) {
            return 0;
        }
#else
        if (a[i] != b[i]) {
            return 0;
        }
#endif
        if (a[i] == '\0') {
            return 1;
        }
    }
    return 1;
}

/* `value.strip()` as [*start, *start + *len). */
static void strip_span(const char *value, const char **start, size_t *len)
{
    size_t n = strlen(value);
    while (n > 0 && py_space(*value)) {
        value++;
        n--;
    }
    while (n > 0 && py_space(value[n - 1])) {
        n--;
    }
    *start = value;
    *len = n;
}

/* `value.strip().lower()` is one of `words`. */
static int is_one_of(const char *value, const char *const *words, size_t count)
{
    const char *s;
    size_t n;
    size_t i;
    size_t k;
    strip_span(value, &s, &n);
    for (i = 0; i < count; i++) {
        if (strlen(words[i]) != n) {
            continue;
        }
        for (k = 0; k < n && ascii_lower(s[k]) == words[i][k]; k++) {
        }
        if (k == n) {
            return 1;
        }
    }
    return 0;
}

static int is_feature_on(const char *value)
{
    return is_one_of(value, FEATURE_ON, COUNT_OF(FEATURE_ON));
}

/* `momwire_serve_client.advisories_mode`: "off" unless MOMWIRE_ADVISORIES
 * names a writing mode. */
static const char *advisories_mode(void)
{
    const char *value = getenv(ADVISORIES_ENV);
    if (value == NULL) {
        return "off";
    }
    if (is_one_of(value, ADVISORIES_DECK, COUNT_OF(ADVISORIES_DECK))) {
        return "deck";
    }
    if (is_one_of(value, ADVISORIES_ALL, COUNT_OF(ADVISORIES_ALL))) {
        return "all";
    }
    return "off";
}

/* `momwire_serve_client.times_requested`: MOMWIRE_TIMES set to anything but
 * a TIMES_OFF word. */
static int times_requested(void)
{
    const char *value = getenv(TIMES_ENV);
    return value != NULL && !is_one_of(value, TIMES_OFF, COUNT_OF(TIMES_OFF));
}

static int cmp_str(const void *a, const void *b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

/* Python's `junction_rule_identity() + feature_identity() +
 * thread_identity() + cpu_pin_identity()`, each element followed by NUL into
 * `out`. */
static int env_elements(buf_t *out)
{
    static const char nul = '\0';
    const char *value;
    char **names = NULL;
    size_t count = 0;
    size_t cap = 0;
    size_t i;
    int failed = 0;
#ifdef _WIN32
    char **env = _environ;
#else
    char **env = environ;
#endif

    value = getenv(JUNCTION_RULE_ENV);
    if (value != NULL && value[0] != '\0') {
        if (buf_add(out, "junction_rule=", 14) != 0 ||
            buf_add(out, value, strlen(value) + 1) != 0) {
            return -1;
        }
    }

    /* feature_identity: a set of "<name>" / "<name>=off", sorted. */
    for (i = 0; env != NULL && env[i] != NULL && !failed; i++) {
        const char *entry = env[i];
        const char *eq = strchr(entry, '=');
        const char *name = NULL;
        size_t name_len = 0;
        size_t prefix_len = strlen(FEATURE_ENV_PREFIX);
        size_t var_len;
        size_t a;
        int default_on = 0;
        int pragma = 0;
        int on;
        const char *s;
        size_t n;
        char *item;
        size_t k;

        if (eq == NULL || eq == entry) {
            continue; /* Windows' "=C:=C:\\..." drive entries among them */
        }
        var_len = (size_t)(eq - entry);
        value = eq + 1;
        if (var_len >= prefix_len && env_name_eq(entry, FEATURE_ENV_PREFIX, prefix_len)) {
            name = entry + prefix_len;
            name_len = var_len - prefix_len;
        } else {
            for (a = 0; a < COUNT_OF(FEATURE_ALIASES); a++) {
                if (strlen(FEATURE_ALIASES[a][0]) == var_len &&
                    env_name_eq(entry, FEATURE_ALIASES[a][0], var_len)) {
                    name = FEATURE_ALIASES[a][1];
                    name_len = strlen(name);
                    break;
                }
            }
            if (name == NULL) {
                continue;
            }
        }
        /* room for "<name>=off=<value>" (the value at most the whole entry) */
        item = (char *)malloc(name_len + sizeof "=off=" + strlen(value));
        if (item == NULL) {
            failed = 1;
            break;
        }
        for (k = 0; k < name_len; k++) {
            item[k] = ascii_lower(name[k]);
        }
        item[name_len] = '\0';
        for (a = 0; a < COUNT_OF(FEATURE_RETIRED); a++) {
            if (strcmp(item, FEATURE_RETIRED[a]) == 0) {
                break;
            }
        }
        if (a < COUNT_OF(FEATURE_RETIRED)) {
            free(item);
            continue;
        }
        for (a = 0; a < COUNT_OF(FEATURE_DEFAULT_ON); a++) {
            if (strcmp(item, FEATURE_DEFAULT_ON[a]) == 0) {
                default_on = 1;
            }
        }
        for (a = 0; a < COUNT_OF(FEATURE_PRAGMA); a++) {
            if (strcmp(item, FEATURE_PRAGMA[a]) == 0) {
                pragma = 1;
            }
        }
        on = is_feature_on(value);
        strip_span(value, &s, &n);
        /* A default-on feature, or a pragma feature
         * (which a deck's pragma card turns on unless its variable says no)
         * keys its explicit "0" as "=off". A pragma feature that is not
         * default-on keys any other off value as "=off=<value>", stripped
         * (momwire#2200: line 2 names the value, so a server started under
         * one spelling must not answer a client under another). */
        if ((default_on || pragma) && n > 0 && !on) {
            memcpy(item + name_len, "=off", sizeof "=off");
            if (pragma && !default_on && !(n == 1 && s[0] == '0')) {
                item[name_len + 4] = '=';
                memcpy(item + name_len + 5, s, n);
                item[name_len + 5 + n] = '\0';
            }
        } else if (default_on || !on) {
            free(item);
            continue;
        }
        for (k = 0; k < count && strcmp(names[k], item) != 0; k++) {
        }
        if (k < count) {
            free(item);
            continue;
        }
        if (count == cap) {
            size_t grown = cap ? cap * 2 : 8;
            char **more = (char **)realloc(names, grown * sizeof *names);
            if (more == NULL) {
                free(item);
                failed = 1;
                break;
            }
            names = more;
            cap = grown;
        }
        names[count++] = item;
    }
    if (!failed && count > 0) {
        qsort(names, count, sizeof *names, cmp_str);
        for (i = 0; i < count && !failed; i++) {
            if (buf_add(out, "feature=", 8) != 0 ||
                buf_add(out, names[i], strlen(names[i]) + 1) != 0) {
                failed = 1;
            }
        }
    }
    for (i = 0; i < count; i++) {
        free(names[i]);
    }
    free(names);
    if (failed) {
        return -1;
    }

    for (i = 0; i < COUNT_OF(THREAD_ENVS); i++) {
        const char *s;
        size_t n;
        value = getenv(THREAD_ENVS[i]);
        if (value == NULL) {
            continue;
        }
        strip_span(value, &s, &n);
        if (n == 0) {
            continue;
        }
        if (buf_add(out, "threads.", 8) != 0 ||
            buf_add(out, THREAD_ENVS[i], strlen(THREAD_ENVS[i])) != 0 ||
            buf_add(out, "=", 1) != 0 || buf_add(out, s, n) != 0 ||
            buf_add(out, &nul, 1) != 0) {
            return -1;
        }
    }

    for (i = 0; i < COUNT_OF(CPU_PIN_ENVS); i++) {
        value = getenv(CPU_PIN_ENVS[i]);
        if (value == NULL) {
            continue;
        }
        if (buf_add(out, "cpu.", 4) != 0 ||
            buf_add(out, CPU_PIN_ENVS[i], strlen(CPU_PIN_ENVS[i])) != 0 ||
            buf_add(out, "=", 1) != 0 ||
            buf_add(out, value, strlen(value) + 1) != 0) {
            return -1;
        }
    }
    return 0;
}

/* Every element the key hashes, each followed by NUL. */
static int key_material(const char *engine_resolved, int nec4, int named_basis,
                        const char *basis, buf_t *out)
{
    static const char nul = '\0';
    const char *fixed[5];
    size_t i;

    fixed[0] = ENGINE_TAG;
    fixed[1] = engine_resolved;
    fixed[2] = IDLE_TIMEOUT_REPR;
    fixed[3] = WIRE_KEY_ELEMENT;
    fixed[4] = ADVISORIES_KEY_ELEMENT;
    for (i = 0; i < COUNT_OF(fixed); i++) {
        if (buf_add(out, fixed[i], strlen(fixed[i]) + 1) != 0) {
            return -1;
        }
    }
    if (nec4 && buf_add(out, NEC4_KEY_ELEMENT, sizeof NEC4_KEY_ELEMENT) != 0) {
        return -1;
    }
    if (named_basis) {
        if (buf_add(out, "basis=", 6) != 0 || buf_add(out, basis, strlen(basis)) != 0 ||
            buf_add(out, &nul, 1) != 0) {
            return -1;
        }
    } else if (buf_add(out, "default", sizeof "default") != 0) {
        return -1;
    }
    return env_elements(out);
}

/* `digest`: sha256 over the elements NUL-JOINED (no trailing NUL), the first
 * sixteen hex digits. */
static int config_key(const char *engine_resolved, int nec4, int named_basis,
                      const char *basis, char out[17])
{
    buf_t material = {NULL, 0, 0};
    sha256_t hash;
    unsigned char digest[32];
    int i;

    if (key_material(engine_resolved, nec4, named_basis, basis, &material) != 0) {
        buf_free(&material);
        note("out of memory composing the server key");
        return -1;
    }
    sha256_init(&hash);
    sha256_update(&hash, material.data, material.len - 1);
    sha256_final(&hash, digest);
    buf_free(&material);

    for (i = 0; i < 8; i++) {
        snprintf(out + i * 2, 3, "%02x", digest[i]);
    }
    out[16] = '\0';
    return 0;
}

/* --------------------------------------------------------------------------
 * the transports
 *
 * Two names for one question, "where is the warm server".  The client tries
 * both on CONNECT because a bundle's daemon may have been started by either
 * side; it PINS one on SPAWN, because the daemon binds and publishes at
 * exactly the `--socket` name it is given, interpreting it under ITS OWN
 * transport -- a `.sock` name handed to a TCP-transport daemon becomes a
 * rendezvous file with the wrong suffix, which no client would ever find.
 * ------------------------------------------------------------------------*/

static void close_sock(sock_t sock)
{
#ifdef _WIN32
    closesocket(sock);
#else
    close(sock);
#endif
}

/* Nothing listening is ONE answer for every unusable shape, because the
 * caller does one thing about all of them. */
static sock_t connect_unix(const char *path)
{
    struct sockaddr_un address;
    sock_t sock;
    size_t len = strlen(path);

    if (len + 1 > sizeof address.sun_path) {
        return BAD_SOCK;
    }
    sock = socket(AF_UNIX, SOCK_STREAM, 0);
    if (sock == BAD_SOCK) {
        /* A build without AF_UNIX at RUNTIME (a Windows older than 10 1803)
         * is not an error here -- it is the .port probe's turn. */
        return BAD_SOCK;
    }
    memset(&address, 0, sizeof address);
    address.sun_family = AF_UNIX;
    memcpy(address.sun_path, path, len + 1);
    if (connect(sock, (struct sockaddr *)&address, (sock_len_t)sizeof address) != 0) {
        close_sock(sock);
        return BAD_SOCK;
    }
    return sock;
}

/* The rendezvous file: `127.0.0.1:<port>\n`, read whole and small.  No file,
 * an empty one, a truncated one, bytes that are not a port -- all "nobody
 * listening", never an error (`read_rendezvous`'s rule). */
static int read_rendezvous(const char *path)
{
    char text[65];
    FILE *handle;
    size_t got;
    char *colon;
    char *cursor;
    long port;

    handle = fopen(path, "rb");
    if (handle == NULL) {
        return -1;
    }
    got = fread(text, 1, sizeof text - 1, handle);
    fclose(handle);
    text[got] = '\0';

    while (got > 0 && (unsigned char)text[got - 1] <= ' ') {
        text[--got] = '\0';
    }
    colon = strrchr(text, ':');
    if (colon == NULL || colon == text || colon[1] == '\0') {
        return -1;
    }
    for (cursor = colon + 1; *cursor != '\0'; cursor++) {
        if (*cursor < '0' || *cursor > '9') {
            return -1;
        }
    }
    port = strtol(colon + 1, NULL, 10);
    if (port <= 0 || port > 65535) {
        return -1;
    }
    return (int)port;
}

static sock_t connect_tcp(const char *rendezvous_path)
{
    struct sockaddr_in address;
    sock_t sock;
    int port = read_rendezvous(rendezvous_path);

    if (port < 0) {
        return BAD_SOCK;
    }
    sock = socket(AF_INET, SOCK_STREAM, 0);
    if (sock == BAD_SOCK) {
        return BAD_SOCK;
    }
    memset(&address, 0, sizeof address);
    address.sin_family = AF_INET;
    address.sin_port = htons((unsigned short)port);
    /* Loopback, and only loopback: the rendezvous is a substitute for a
     * filesystem path, not a network service, and a published host that was
     * not 127.0.0.1 would be this client reaching a service that is not
     * ours (`publish_rendezvous` writes no other). */
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(sock, (struct sockaddr *)&address, (sock_len_t)sizeof address) != 0) {
        close_sock(sock);
        return BAD_SOCK;
    }
    return sock;
}

static sock_t connect_any(const char *unix_path, const char *tcp_path)
{
    sock_t sock = connect_unix(unix_path);
    if (sock != BAD_SOCK) {
        return sock;
    }
    return connect_tcp(tcp_path);
}

/* --------------------------------------------------------------------------
 * the lock
 *
 * Two spellings of ONE property -- the OS releases it when the holder dies --
 * which is why the obtain dance locks rather than creating an O_EXCL
 * lockfile: a client killed mid-spawn costs one retry, not a wedged directory
 * every future client has to age out with a heuristic.
 * ------------------------------------------------------------------------*/

static lock_t take_lock(const char *path)
{
#ifdef _WIN32
    HANDLE handle = CreateFileA(path, GENERIC_READ | GENERIC_WRITE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                                OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    OVERLAPPED region;
    if (handle == INVALID_HANDLE_VALUE) {
        return NO_LOCK;
    }
    memset(&region, 0, sizeof region);
    /* Blocking and exclusive: the losers of a 16-client race must wait for
     * the winner's server rather than start a second one. */
    if (!LockFileEx(handle, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &region)) {
        CloseHandle(handle);
        return NO_LOCK;
    }
    return handle;
#else
    /* O_CLOEXEC because a flock is held by the open FILE DESCRIPTION and
     * survives fork: a daemon that inherited this descriptor would hold the
     * lock for its whole 900 s life and every later client would block on
     * it.  (`spawn_server`'s close_fds=True is the Python side of this.) */
    int fd = open(path, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) {
        return NO_LOCK;
    }
    while (flock(fd, LOCK_EX) != 0) {
        if (errno != EINTR) {
            close(fd);
            return NO_LOCK;
        }
    }
    return fd;
#endif
}

static void release_lock(lock_t lock)
{
#ifdef _WIN32
    OVERLAPPED region;
    memset(&region, 0, sizeof region);
    UnlockFileEx(lock, 0, 1, 0, &region);
    CloseHandle(lock);
#else
    flock(lock, LOCK_UN);
    close(lock);
#endif
}

/* --------------------------------------------------------------------------
 * launching children
 *
 * `log_path` non-NULL routes stdout and stderr to that file, appending:
 * a server writing to an inherited pipe would corrupt some other client's
 * transcript the day a deck warns.  `detached` is the daemon's promise that
 * it outlives the client that started it and never sees that console's
 * Ctrl-C -- start_new_session on POSIX, DETACHED_PROCESS |
 * CREATE_NEW_PROCESS_GROUP on the OS that has no sessions.
 * ------------------------------------------------------------------------*/

#ifdef _WIN32
/* CreateProcess takes a COMMAND LINE, not an argv, and the child's CRT
 * splits it back apart under the MSVC rules.  Every argument is quoted
 * unconditionally: bundle paths carry spaces, and an empty argument (the
 * `--basis ""` of a name that asked for a basis and named none) only
 * survives as a literal pair of quotes. */
static int quote_argument(char *out, size_t cap, size_t *len, const char *arg)
{
    size_t i = 0;
    size_t backslashes;
    size_t n;

#define PUT(ch)                                                                \
    do {                                                                       \
        if (*len + 1 >= cap) {                                                 \
            return -1;                                                         \
        }                                                                      \
        out[(*len)++] = (ch);                                                  \
    } while (0)

    PUT('"');
    for (;;) {
        backslashes = 0;
        while (arg[i] == '\\') {
            backslashes++;
            i++;
        }
        if (arg[i] == '\0') {
            /* Trailing backslashes would escape the closing quote. */
            for (n = 0; n < backslashes * 2; n++) {
                PUT('\\');
            }
            break;
        }
        if (arg[i] == '"') {
            for (n = 0; n < backslashes * 2 + 1; n++) {
                PUT('\\');
            }
            PUT('"');
        } else {
            for (n = 0; n < backslashes; n++) {
                PUT('\\');
            }
            PUT(arg[i]);
        }
        i++;
    }
    PUT('"');
    out[*len] = '\0';
    return 0;
#undef PUT
}

static int compose_command_line(char *out, size_t cap, char *const args[])
{
    size_t len = 0;
    int i;

    for (i = 0; args[i] != NULL; i++) {
        if (i > 0) {
            if (len + 1 >= cap) {
                return -1;
            }
            out[len++] = ' ';
        }
        if (quote_argument(out, cap, &len, args[i]) != 0) {
            return -1;
        }
    }
    out[len] = '\0';
    return 0;
}
#endif

static proc_t launch(const char *exe, char *const args[], const char *log_path,
                     int detached, int keep_stdin)
{
#ifdef _WIN32
    char command[PATH_CAP * 4];
    SECURITY_ATTRIBUTES inheritable;
    STARTUPINFOA startup;
    PROCESS_INFORMATION info;
    HANDLE null_in = INVALID_HANDLE_VALUE;
    HANDLE log = INVALID_HANDLE_VALUE;
    HANDLE stdin_dup = INVALID_HANDLE_VALUE;
    DWORD flags = CREATE_NO_WINDOW;

    if (compose_command_line(command, sizeof command, args) != 0) {
        note("engine command line is too long");
        return NO_PROC;
    }

    memset(&inheritable, 0, sizeof inheritable);
    inheritable.nLength = sizeof inheritable;
    inheritable.bInheritHandle = TRUE;

    /* Read AND write: this handle is the child's stdin always, and stands in
     * for a missing console on the output side below. */
    null_in = CreateFileA("NUL", GENERIC_READ | GENERIC_WRITE,
                          FILE_SHARE_READ | FILE_SHARE_WRITE, &inheritable,
                          OPEN_EXISTING, 0, NULL);
    if (null_in == INVALID_HANDLE_VALUE) {
        note("cannot open NUL: %s", os_error());
        return NO_PROC;
    }
    if (log_path != NULL) {
        log = CreateFileA(log_path, FILE_APPEND_DATA,
                          FILE_SHARE_READ | FILE_SHARE_WRITE, &inheritable,
                          OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        if (log == INVALID_HANDLE_VALUE) {
            CloseHandle(null_in);
            note("cannot open %s: %s", log_path, os_error());
            return NO_PROC;
        }
    }

    memset(&startup, 0, sizeof startup);
    startup.cb = sizeof startup;
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = null_in;
    if (keep_stdin) {
        /* The streaming call (`- -`): the engine reads THIS process's stdin,
         * duplicated inheritable (a pipe SimNEC handed over need not be). */
        HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
        if (in != NULL && in != INVALID_HANDLE_VALUE &&
            DuplicateHandle(GetCurrentProcess(), in, GetCurrentProcess(), &stdin_dup, 0,
                            TRUE, DUPLICATE_SAME_ACCESS)) {
            startup.hStdInput = stdin_dup;
        }
    }
    if (log != INVALID_HANDLE_VALUE) {
        startup.hStdOutput = log;
        startup.hStdError = log;
    } else {
        /* No log means rung 3, whose transcript belongs to whoever launched
         * this client.  A parent with no console has NULL there, and
         * STARTF_USESTDHANDLES refuses NULL, so NUL stands in. */
        startup.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
        startup.hStdError = GetStdHandle(STD_ERROR_HANDLE);
        if (startup.hStdOutput == NULL || startup.hStdOutput == INVALID_HANDLE_VALUE) {
            startup.hStdOutput = null_in;
        }
        if (startup.hStdError == NULL || startup.hStdError == INVALID_HANDLE_VALUE) {
            startup.hStdError = null_in;
        }
    }
    memset(&info, 0, sizeof info);
    if (detached) {
        /* The daemon must not inherit ONE handle beyond the three std slots.
         * `bInheritHandles = TRUE` alone duplicates EVERY inheritable handle
         * in this process into the child -- including whatever pipes stand
         * behind this launcher's own stdout/stderr -- and a 900 s daemon
         * holding a duplicate of a pipe's write end means whoever launched
         * THIS process reads EOF only when the daemon dies.  The first
         * Windows canary hung its harness exactly there (the POSIX branch is
         * immune: dup2 REPLACES fds 1 and 2, it does not add copies).
         * PROC_THREAD_ATTRIBUTE_HANDLE_LIST is CreateProcess's spelling of
         * `close_fds=True` -- inheritance restricted to the listed handles.
         * The one-shot child stays on the plain path below: it inherits this
         * launcher's std handles BY DESIGN, and it exits, so its extra
         * duplicates die with it. */
        HANDLE keep[3];
        STARTUPINFOEXA extended;
        SIZE_T attr_size = 0;
        LPPROC_THREAD_ATTRIBUTE_LIST attrs;
        int kept = 0;
        int started;

        /* Deduplicated: the daemon's hStdOutput and hStdError are the SAME
         * log handle, and a handle listed twice makes CreateProcess refuse
         * the whole list (ERROR_INVALID_PARAMETER) — the second canary's
         * finding: the spawn failed outright and the ladder carried every
         * launch at one-shot speed. */
        keep[kept++] = startup.hStdInput;
        if (startup.hStdOutput != startup.hStdInput) {
            keep[kept++] = startup.hStdOutput;
        }
        if (startup.hStdError != startup.hStdInput &&
            startup.hStdError != startup.hStdOutput) {
            keep[kept++] = startup.hStdError;
        }

        InitializeProcThreadAttributeList(NULL, 1, 0, &attr_size);
        attrs = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(attr_size);
        if (attrs == NULL ||
            !InitializeProcThreadAttributeList(attrs, 1, 0, &attr_size) ||
            !UpdateProcThreadAttribute(attrs, 0,
                                       PROC_THREAD_ATTRIBUTE_HANDLE_LIST, keep,
                                       (SIZE_T)kept * sizeof(HANDLE), NULL,
                                       NULL)) {
            note("cannot restrict the daemon's handles: %s", os_error());
            free(attrs);
            CloseHandle(null_in);
            if (log != INVALID_HANDLE_VALUE) {
                CloseHandle(log);
            }
            return NO_PROC;
        }
        memset(&extended, 0, sizeof extended);
        extended.StartupInfo = startup;
        extended.StartupInfo.cb = sizeof extended;
        extended.lpAttributeList = attrs;
        flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP |
                EXTENDED_STARTUPINFO_PRESENT;

        started = CreateProcessA(exe, command, NULL, NULL, TRUE, flags, NULL,
                                 NULL, &extended.StartupInfo, &info);
        if (!started) {
            /* Before the attribute-list teardown, which may clobber it. */
            note("cannot start %s: %s", exe, os_error());
        }
        DeleteProcThreadAttributeList(attrs);
        free(attrs);
        if (!started) {
            CloseHandle(null_in);
            if (log != INVALID_HANDLE_VALUE) {
                CloseHandle(log);
            }
            return NO_PROC;
        }
    } else if (!CreateProcessA(exe, command, NULL, NULL, TRUE, flags, NULL,
                               NULL, &startup, &info)) {
        note("cannot start %s: %s", exe, os_error());
        CloseHandle(null_in);
        if (log != INVALID_HANDLE_VALUE) {
            CloseHandle(log);
        }
        if (stdin_dup != INVALID_HANDLE_VALUE) {
            CloseHandle(stdin_dup);
        }
        return NO_PROC;
    }
    CloseHandle(info.hThread);
    CloseHandle(null_in);
    if (stdin_dup != INVALID_HANDLE_VALUE) {
        CloseHandle(stdin_dup);
    }
    if (log != INVALID_HANDLE_VALUE) {
        CloseHandle(log);
    }
    return info.hProcess;
#else
    pid_t child = fork();
    int null_in;
    int log;

    if (child < 0) {
        note("cannot fork: %s", strerror(errno));
        return NO_PROC;
    }
    if (child > 0) {
        return child;
    }

    if (detached) {
        setsid();
    }
    null_in = keep_stdin ? -1 : open("/dev/null", O_RDONLY);
    if (null_in >= 0) {
        dup2(null_in, 0);
        if (null_in > 2) {
            close(null_in);
        }
    }
    if (log_path != NULL) {
        log = open(log_path, O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (log >= 0) {
            dup2(log, 1);
            dup2(log, 2);
            if (log > 2) {
                close(log);
            }
        }
    }
    execv(exe, args);
    /* Only reachable when exec failed; 127 is the shell's own spelling of
     * "command not found", and the parent reads it as rung 3 failing. */
    _exit(127);
#endif
}

/* Still importing NumPy, or dead at start-up?  Without this a
 * misconfiguration is a client that waits out the whole spawn timeout in
 * silence. */
static int process_alive(proc_t child)
{
#ifdef _WIN32
    DWORD status = 0;
    if (!GetExitCodeProcess(child, &status)) {
        return 0;
    }
    return status == STILL_ACTIVE;
#else
    int status = 0;
    pid_t seen = waitpid(child, &status, WNOHANG);
    return seen == 0;
#endif
}

/* The child's exit status, or -1 if it outlived `timeout`. */
static int wait_for(proc_t child, double timeout)
{
#ifdef _WIN32
    DWORD status = 0;
    if (WaitForSingleObject(child, (DWORD)(timeout * 1000.0)) != WAIT_OBJECT_0) {
        return -1;
    }
    if (!GetExitCodeProcess(child, &status)) {
        return -1;
    }
    return (int)status;
#else
    double deadline = now_seconds() + timeout;
    for (;;) {
        int status = 0;
        pid_t seen = waitpid(child, &status, WNOHANG);
        if (seen == child) {
            if (WIFEXITED(status)) {
                return WEXITSTATUS(status);
            }
            return -1;
        }
        if (seen < 0 && errno != EINTR) {
            return -1;
        }
        if (now_seconds() >= deadline) {
            return -1;
        }
        sleep_ms(POLL_MIN_MS);
    }
#endif
}

static void forget_process(proc_t child)
{
#ifdef _WIN32
    CloseHandle(child);
#else
    (void)child;
#endif
}

/* --------------------------------------------------------------------------
 * the 4nec2 front end (momwire#1488)
 * ------------------------------------------------------------------------*/

/* `<printout stem>.GMO`: `momwire_serve_client.gmo_path`, which is
 * `os.path.splitext` -- the extension is the last dot of the last path
 * component, provided some character before it in that component is not a
 * dot (so `.out` and `..out` have none), and a path with none gets the
 * suffix appended. */
static int gmo_path_of(const char *printout, char *out, size_t cap)
{
    size_t len = strlen(printout);
    size_t base = 0;
    size_t stem = len;
    size_t i;

    for (i = 0; i < len; i++) {
        if (is_sep(printout[i])) {
            base = i + 1;
        }
    }
    i = base;
    while (i < len && printout[i] == '.') {
        i++;
    }
    for (; i < len; i++) {
        if (printout[i] == '.') {
            stem = i;
        }
    }
    if (stem + sizeof GMO_SUFFIX > cap) {
        return -1;
    }
    memcpy(out, printout, stem);
    memcpy(out + stem, GMO_SUFFIX, sizeof GMO_SUFFIX);
    return 0;
}

static int is_space(char c)
{
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' ||
           c == '\f';
}

/* One path line off stdin: surrounding whitespace stripped, then ONE pair of
 * surrounding double quotes (`momwire_serve_client.strip_path_line`, as Ward
 * AE6TY's port reads a quoted `.tmp` line).  Returns 1 for a path, 0 when
 * stdin ended or the line strips to nothing (the name is missing), -1 for a
 * line too long to be a path this launcher can hold. */
static int stdin_path(char *out, size_t cap)
{
    size_t len;
    size_t start = 0;

    if (fgets(out, (int)cap, stdin) == NULL) {
        return 0;
    }
    len = strlen(out);
    if (len == cap - 1 && out[len - 1] != '\n' && !feof(stdin)) {
        return -1;
    }
    while (len > 0 && is_space(out[len - 1])) {
        out[--len] = '\0';
    }
    while (start < len && is_space(out[start])) {
        start++;
    }
    if (len - start >= 2 && out[start] == '"' && out[len - 1] == '"') {
        out[--len] = '\0';
        start++;
    }
    if (start > 0) {
        memmove(out, out + start, len - start + 1);
    }
    return out[0] != '\0';
}

static int stdin_is_terminal(void)
{
#ifdef _WIN32
    return _isatty(_fileno(stdin));
#else
    return isatty(fileno(stdin));
#endif
}

/* --------------------------------------------------------------------------
 * files and the wire
 * ------------------------------------------------------------------------*/

static int read_whole_file(const char *path, buf_t *out)
{
    FILE *handle = fopen(path, "rb");
    char chunk[RECV_CHUNK];

    if (handle == NULL) {
        note("cannot read %s: %s", path, strerror(errno));
        return -1;
    }
    for (;;) {
        size_t got = fread(chunk, 1, sizeof chunk, handle);
        if (got > 0 && buf_add(out, chunk, got) != 0) {
            fclose(handle);
            note("out of memory reading %s", path);
            return -1;
        }
        if (got < sizeof chunk) {
            break;
        }
    }
    if (ferror(handle)) {
        fclose(handle);
        note("cannot read %s", path);
        return -1;
    }
    fclose(handle);
    return 0;
}

/* Binary mode, verbatim: the bytes on the wire ARE the file, CRLF and
 * latin-1 included, and a text-mode write would translate them twice. */
static int write_whole_file(const char *path, const char *data, size_t len)
{
    FILE *handle = fopen(path, "wb");
    if (handle == NULL) {
        note("cannot write %s: %s", path, strerror(errno));
        return -1;
    }
    if (len > 0 && fwrite(data, 1, len, handle) != len) {
        fclose(handle);
        note("cannot write %s", path);
        return -1;
    }
    if (fclose(handle) != 0) {
        note("cannot write %s", path);
        return -1;
    }
    return 0;
}

static int send_all(sock_t sock, const char *data, size_t len)
{
    size_t sent = 0;
    while (sent < len) {
        int chunk = (int)(len - sent > RECV_CHUNK ? RECV_CHUNK : len - sent);
#ifdef _WIN32
        int wrote = send(sock, data + sent, chunk, 0);
        if (wrote <= 0) {
            return -1;
        }
#else
        ssize_t wrote = send(sock, data + sent, (size_t)chunk, 0);
        if (wrote < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (wrote == 0) {
            return -1;
        }
#endif
        sent += (size_t)wrote;
    }
    return 0;
}

/* RECV_TIMEOUT, or the environment's positive number of seconds. */
static double recv_timeout(void)
{
    const char *value = getenv(RECV_TIMEOUT_ENV);
    char *end = NULL;
    double seconds;
    if (value == NULL || value[0] == '\0' || strchr(value, 'x') != NULL ||
        strchr(value, 'X') != NULL) {
        return RECV_TIMEOUT; /* no hex: Python's float() reads none */
    }
    seconds = strtod(value, &end);
    while (end != NULL && *end != '\0' && py_space(*end)) {
        end++;
    }
    if (end == value || end == NULL || *end != '\0' || !(seconds > 0.0) ||
        seconds > 1e6) {
        return RECV_TIMEOUT;
    }
    return seconds;
}

/* A bound on each recv(): SO_RCVTIMEO is a DWORD of milliseconds on Windows
 * and a timeval elsewhere -- one property, two spellings. */
static int set_recv_timeout(sock_t sock, double seconds)
{
#ifdef _WIN32
    DWORD ms = (DWORD)(seconds * 1000.0);
    if (ms == 0) {
        ms = 1;
    }
    return setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, (const char *)&ms,
                      (int)sizeof ms) == 0
               ? 0
               : -1;
#else
    struct timeval bound;
    bound.tv_sec = (time_t)seconds;
    bound.tv_usec = (long)((seconds - (double)bound.tv_sec) * 1e6);
    if (bound.tv_sec == 0 && bound.tv_usec == 0) {
        bound.tv_usec = 1000;
    }
    return setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &bound, sizeof bound) == 0 ? 0
                                                                                  : -1;
#endif
}

/* 0 at the server's close, -1 on a socket error, -2 when the bound set by
 * set_recv_timeout passed with nothing arriving. */
static int recv_to_eof(sock_t sock, buf_t *out)
{
    char chunk[RECV_CHUNK];
    for (;;) {
#ifdef _WIN32
        int got = recv(sock, chunk, (int)sizeof chunk, 0);
        if (got < 0 && WSAGetLastError() == WSAETIMEDOUT) {
            return -2;
        }
#else
        ssize_t got = recv(sock, chunk, sizeof chunk, 0);
        if (got < 0 && errno == EINTR) {
            continue;
        }
        if (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            return -2;
        }
#endif
        if (got < 0) {
            return -1;
        }
        if (got == 0) {
            return 0;
        }
        if (buf_add(out, chunk, (size_t)got) != 0) {
            return -1;
        }
    }
}

/* --------------------------------------------------------------------------
 * the ladder
 * ------------------------------------------------------------------------*/

typedef struct {
    char engine[PATH_CAP];      /* the bundle's frozen exe, as launched */
    char engine_key[PATH_CAP];  /* its resolved path -- a hash input */
    char basis[256];            /* the suffix this name selected */
    int named_basis;            /* whether the name selected one at all */
    int nec4;                   /* whether the name selects the NEC-4.2 slot */
    int en_optional;            /* the paths came from stdin (momwire#1488) */
    char unix_path[PATH_CAP];   /* <runtime>/<key>.sock */
    char tcp_path[PATH_CAP];    /* <runtime>/<key>.port */
    char address[PATH_CAP];     /* the one this client would SPAWN on */
    char log_path[PATH_CAP];    /* <address>.log */
    char lock_path[PATH_CAP];   /* <runtime>/<key>.lock */
    const char *pin;            /* "unix" or "tcp" -- the spawn's transport */
    int pin_is_ours;            /* the child needs it set only if we chose it */
} setup_t;

/* The pin: the environment's word when it has one -- a box running the whole
 * TCP path on purpose must have its daemon follow -- and otherwise the
 * platform's own answer.  On Windows that is TCP unconditionally, because
 * the frozen CPython there has no socket.AF_UNIX (the first canary proved
 * it) and a daemon cannot bind a transport its interpreter lacks. */
static void choose_pin(setup_t *setup)
{
    char chosen[16];
    const char *env = getenv(TRANSPORT_ENV);
    size_t i;

#ifdef _WIN32
    setup->pin = "tcp";
#else
    setup->pin = "unix";
#endif
    setup->pin_is_ours = 1;
    if (env == NULL || env[0] == '\0') {
        return;
    }
    /* Whatever it says, the child inherits it; we only have to read it well
     * enough to name the matching address file.  A value that is neither
     * transport is the daemon's to refuse by name, and the ladder is what
     * catches the refusal. */
    setup->pin_is_ours = 0;
    chosen[0] = '\0';
    for (i = 0; env[i] != '\0' && i < sizeof chosen - 1; i++) {
        char c = env[i];
        chosen[i] = (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c;
        chosen[i + 1] = '\0';
    }
    if (strcmp(chosen, "tcp") == 0) {
        setup->pin = "tcp";
    } else if (strcmp(chosen, "unix") == 0) {
        setup->pin = "unix";
    }
}

/* The engine this name spawns and the basis it asks for: the half of `plan`
 * that touches nothing on disk, which `-key-elements` shares. */
static int identify(setup_t *setup, const char *argv0)
{
    char directory[PATH_CAP];

    own_directory(argv0, directory, sizeof directory);
    if (join_path(setup->engine, sizeof setup->engine, directory, ENGINE_NAME) != 0) {
        note("bundle path is too long");
        return -1;
    }
    resolve_path(setup->engine, setup->engine_key, sizeof setup->engine_key);
    setup->named_basis =
        basis_of(argv0, setup->basis, sizeof setup->basis, &setup->nec4);
    return 0;
}

static int plan(setup_t *setup, const char *argv0)
{
    char runtime[PATH_CAP];
    char key[17];

    if (identify(setup, argv0) != 0) {
        return -1;
    }
    if (runtime_dir(runtime, sizeof runtime) != 0) {
        return -1;
    }
    if (config_key(setup->engine_key, setup->nec4, setup->named_basis, setup->basis,
                   key) != 0) {
        return -1;
    }

    if (snprintf(setup->unix_path, sizeof setup->unix_path, "%s%c%s%s", runtime,
                 DIR_SEP, key, UNIX_SUFFIX) >= (int)sizeof setup->unix_path ||
        snprintf(setup->tcp_path, sizeof setup->tcp_path, "%s%c%s%s", runtime,
                 DIR_SEP, key, TCP_SUFFIX) >= (int)sizeof setup->tcp_path ||
        snprintf(setup->lock_path, sizeof setup->lock_path, "%s%c%s.lock", runtime,
                 DIR_SEP, key) >= (int)sizeof setup->lock_path) {
        note("runtime directory name is too long");
        return -1;
    }

    choose_pin(setup);
#ifndef _WIN32
    /* momwire#2406: a unix address over sun_path (108 bytes on Linux, 104 on
     * macOS, terminator included) can be neither connected to nor bound.
     * Refuse it by name here -- the daemon would only die at bind() inside a
     * detached process, and the client would wait out its spawn for nothing. */
    if (strcmp(setup->pin, "unix") == 0) {
        struct sockaddr_un limit;
        size_t have = strlen(setup->unix_path);
        if (have + 1 > sizeof limit.sun_path) {
            note("socket path is %lu bytes, over the %lu-byte AF_UNIX limit: %s "
                 "(set MOMWIRE_PORTAL_RUNTIME_DIR to a shorter directory)",
                 (unsigned long)have, (unsigned long)(sizeof limit.sun_path - 1),
                 setup->unix_path);
            return -1;
        }
    }
#endif
    copy_str(setup->address, sizeof setup->address,
             strcmp(setup->pin, "tcp") == 0 ? setup->tcp_path : setup->unix_path);
    if (snprintf(setup->log_path, sizeof setup->log_path, "%s.log", setup->address) >=
        (int)sizeof setup->log_path) {
        note("runtime directory name is too long");
        return -1;
    }
    return 0;
}

/* Rung 2's spawn.  The daemon binds and publishes at exactly the `--socket`
 * name it is handed, so the pin and the name are set together or not at all. */
static proc_t spawn_daemon(const setup_t *setup)
{
    char *args[14];
    int n = 0;

    if (!file_exists(setup->engine)) {
        note("no engine at %s", setup->engine);
        return NO_PROC;
    }
    if (setup->pin_is_ours) {
#ifdef _WIN32
        SetEnvironmentVariableA(TRANSPORT_ENV, setup->pin);
#else
        setenv(TRANSPORT_ENV, setup->pin, 1);
#endif
    }

    args[n++] = (char *)setup->engine;
    args[n++] = (char *)"--serve";
    args[n++] = (char *)"--socket";
    args[n++] = (char *)setup->address;
    args[n++] = (char *)"--idle-timeout";
    args[n++] = (char *)IDLE_TIMEOUT_REPR;
    args[n++] = (char *)"--log";
    args[n++] = (char *)setup->log_path;
    if (setup->named_basis) {
        /* Verbatim, empty included: a name that asked for a basis and spelt
         * it wrong must reach the engine's refusal by that name. */
        args[n++] = (char *)"--basis";
        args[n++] = (char *)setup->basis;
    }
    if (setup->nec4) {
        args[n++] = (char *)"--dialect";
        args[n++] = (char *)"nec4";
    }
    args[n] = NULL;
    return launch(setup->engine, args, setup->log_path, 1, 0);
}

/* Rungs 1 and 2: a connected socket, starting the server if nobody answers.
 *
 * The fast path takes no lock at all -- a live server answers connect and
 * that is the whole story.  Only a failed connect enters the slow path, and
 * there the lock serialises the decision so a crew firing sixteen clients at
 * once starts ONE server: the losers block, and by the time they hold the
 * lock the winner's server is listening, so their retry is the fast path. */
static sock_t obtain(const setup_t *setup)
{
    lock_t lock;
    proc_t child;
    sock_t sock;
    double deadline;
    unsigned delay = POLL_MIN_MS;

    sock = connect_any(setup->unix_path, setup->tcp_path);
    if (sock != BAD_SOCK) {
        return sock;
    }

    lock = take_lock(setup->lock_path);
    if (lock == NO_LOCK) {
        note("cannot lock %s: %s", setup->lock_path, os_error());
        return BAD_SOCK;
    }

    sock = connect_any(setup->unix_path, setup->tcp_path);
    if (sock != BAD_SOCK) {
        release_lock(lock);
        return sock;
    }
    /* Whatever is on disk answered nothing, and under the lock is the only
     * place removing it is safe: a socket with nothing behind it, or a
     * rendezvous naming a port nobody answers, is litter the next bind must
     * not trip over. */
    if (file_exists(setup->unix_path)) {
        remove_file(setup->unix_path);
    }
    if (file_exists(setup->tcp_path)) {
        remove_file(setup->tcp_path);
    }

    child = spawn_daemon(setup);
    if (child == NO_PROC) {
        release_lock(lock);
        return BAD_SOCK;
    }

    deadline = now_seconds() + SPAWN_TIMEOUT;
    for (;;) {
        sock = connect_any(setup->unix_path, setup->tcp_path);
        if (sock != BAD_SOCK) {
            forget_process(child);
            release_lock(lock);
            return sock;
        }
        if (!process_alive(child)) {
            /* One more try before believing it: a server that bound, was
             * answered and exited between the connect above and this probe
             * is a lost race, not a failure. */
            sock = connect_any(setup->unix_path, setup->tcp_path);
            if (sock != BAD_SOCK) {
                forget_process(child);
                release_lock(lock);
                return sock;
            }
            note("the engine daemon exited without answering %s", setup->address);
            forget_process(child);
            release_lock(lock);
            return BAD_SOCK;
        }
        if (now_seconds() >= deadline) {
            note("the engine daemon did not answer %s in %gs", setup->address,
                 SPAWN_TIMEOUT);
            forget_process(child);
            release_lock(lock);
            return BAD_SOCK;
        }
        sleep_ms(delay);
        delay = delay * 3u / 2u;
        if (delay > POLL_MAX_MS) {
            delay = POLL_MAX_MS;
        }
    }
}

/* The times frame at the head of `*data`, when there is one
 * (`momwire_serve_client.split_times`): `*line` is its body, and `*data` /
 * `*len` step past it.  A frame that never closes is not an answer this
 * engine writes. */
static int split_times(const char **data, size_t *len, const char **line,
                       size_t *line_len)
{
    size_t i;

    *line = NULL;
    *line_len = 0;
    if (*len < TIMES_FRAME_START_LEN ||
        memcmp(*data, TIMES_FRAME_START, TIMES_FRAME_START_LEN) != 0) {
        return 0;
    }
    for (i = TIMES_FRAME_START_LEN; i + TIMES_FRAME_END_LEN <= *len; i++) {
        if (memcmp(*data + i, TIMES_FRAME_END, TIMES_FRAME_END_LEN) == 0) {
            break;
        }
    }
    if (i + TIMES_FRAME_END_LEN > *len) {
        note("the resident engine's times frame never closed");
        return -1;
    }
    *line = *data + TIMES_FRAME_START_LEN;
    *line_len = i - TIMES_FRAME_START_LEN;
    *data += i + TIMES_FRAME_END_LEN;
    *len -= i + TIMES_FRAME_END_LEN;
    return 0;
}

/* `momwire_eznec_client._report_times`: the engine's `times:` line read
 * back into its cells (`parse_times_line`), this launcher's printout write
 * added to `write`, and the line written whole on stderr as `times_line`
 * spells it -- every cell, then `other` (what no cell claimed, never below
 * zero) and `total`, then the three ground counts.  No line, or one that is
 * not a `times:` line, contributes nothing. */
static void report_times(const char *line, size_t line_len, double started,
                         double wrote)
{
    double cells[COUNT_OF(TIMES_CELLS)];
    long ground[COUNT_OF(TIMES_GROUND)];
    long threads = 0;
    long runs = 0;
    char text[TIMES_LINE_CAP];
    char *cursor;
    double done;
    double claimed = 0.0;
    double total;
    double other;
    size_t i;

    for (i = 0; i < COUNT_OF(TIMES_CELLS); i++) {
        cells[i] = 0.0;
    }
    for (i = 0; i < COUNT_OF(TIMES_GROUND); i++) {
        ground[i] = 0;
    }
    if (line != NULL && line_len < sizeof text) {
        memcpy(text, line, line_len);
        text[line_len] = '\0';
        cursor = text;
        while (*cursor != '\0' && py_space(*cursor)) {
            cursor++;
        }
        if (strncmp(cursor, "times:", 6) == 0 &&
            (cursor[6] == '\0' || py_space(cursor[6]))) {
            cursor += 6;
            for (;;) {
                char *item;
                char *eq;
                size_t key_len;
                while (*cursor != '\0' && py_space(*cursor)) {
                    cursor++;
                }
                if (*cursor == '\0') {
                    break;
                }
                item = cursor;
                while (*cursor != '\0' && !py_space(*cursor)) {
                    cursor++;
                }
                if (*cursor != '\0') {
                    *cursor++ = '\0';
                }
                eq = strchr(item, '=');
                if (eq == NULL) {
                    continue;
                }
                *eq = '\0';
                key_len = strlen(item);
                if (key_len > 3 && strcmp(item + key_len - 3, "_ms") == 0) {
                    item[key_len - 3] = '\0';
                    for (i = 0; i < COUNT_OF(TIMES_CELLS); i++) {
                        if (strcmp(item, TIMES_CELLS[i]) == 0) {
                            cells[i] = strtod(eq + 1, NULL);
                        }
                    }
                } else if (strncmp(item, "ground_", 7) == 0) {
                    for (i = 0; i < COUNT_OF(TIMES_GROUND); i++) {
                        if (strcmp(item + 7, TIMES_GROUND[i]) == 0) {
                            ground[i] = strtol(eq + 1, NULL, 10);
                        }
                    }
                } else if (strcmp(item, "threads") == 0) {
                    threads = strtol(eq + 1, NULL, 10);
                } else if (strcmp(item, "runs") == 0) {
                    runs = strtol(eq + 1, NULL, 10);
                }
            }
        }
    }

    done = precise_seconds();
    for (i = 0; i < COUNT_OF(TIMES_CELLS); i++) {
        if (strcmp(TIMES_CELLS[i], "write") == 0) {
            cells[i] = cells[i] + (done - wrote) * 1e3;
        }
    }
    total = (done - started) * 1e3;
    fprintf(stderr, "times: route=%s threads=%ld runs=%ld", TIMES_ROUTE, threads, runs);
    for (i = 0; i < COUNT_OF(TIMES_CELLS); i++) {
        claimed += cells[i];
        fprintf(stderr, " %s_ms=%.3f", TIMES_CELLS[i], cells[i]);
    }
    other = total - claimed;
    if (other < 0.0) {
        other = 0.0;
    }
    fprintf(stderr, " other_ms=%.3f total_ms=%.3f", other, total);
    for (i = 0; i < COUNT_OF(TIMES_GROUND); i++) {
        fprintf(stderr, " ground_%s=%ld", TIMES_GROUND[i], ground[i]);
    }
    fputc('\n', stderr);
    fflush(stderr);
}

/* The advisories frame at the head of `*data`, when there is one: its body
 * (CRLF to LF, which a text-mode stderr turns back on Windows) goes to
 * stderr after the printout is written, and `*data` / `*len` step past it.
 * A frame that never closes is not an answer this engine writes. */
static int split_advisories(const char **data, size_t *len, const char **body,
                            size_t *body_len)
{
    size_t i;

    *body = NULL;
    *body_len = 0;
    if (*len < ADVISORIES_FRAME_START_LEN ||
        memcmp(*data, ADVISORIES_FRAME_START, ADVISORIES_FRAME_START_LEN) != 0) {
        return 0;
    }
    for (i = ADVISORIES_FRAME_START_LEN; i + ADVISORIES_FRAME_END_LEN <= *len; i++) {
        if (memcmp(*data + i, ADVISORIES_FRAME_END, ADVISORIES_FRAME_END_LEN) == 0) {
            break;
        }
    }
    if (i + ADVISORIES_FRAME_END_LEN > *len) {
        note("the resident engine's advisories frame never closed");
        return -1;
    }
    *body = *data + ADVISORIES_FRAME_START_LEN;
    *body_len = i - ADVISORIES_FRAME_START_LEN;
    *data += i + ADVISORIES_FRAME_END_LEN;
    *len -= i + ADVISORIES_FRAME_END_LEN;
    return 0;
}

/* `momwire_serve_client.served_advisories`: the divider naming the deck
 * (its head cut to "..." past ADVISORIES_LABEL_ROOM bytes), then the frame,
 * when the frame holds an advisory; the cap's note alone without one. */
static void write_advisories(const char *body, size_t len, const char *deck_path)
{
    size_t i;
    if (len == 0) {
        return;
    }
    if (!(len == ADVISORIES_CAPPED_LEN &&
          memcmp(body, ADVISORIES_CAPPED, ADVISORIES_CAPPED_LEN) == 0)) {
        size_t label_len = strlen(deck_path);
        fputs(ADVISORIES_DIVIDER_HEAD, stderr);
        if (label_len > ADVISORIES_LABEL_ROOM) {
            fputs("...", stderr);
            deck_path += label_len - (ADVISORIES_LABEL_ROOM - 3);
        }
        fputs(deck_path, stderr);
        fputc('\n', stderr);
    }
    for (i = 0; i < len; i++) {
        if (body[i] == '\r' && i + 1 < len && body[i + 1] == '\n') {
            continue;
        }
        fputc((unsigned char)body[i], stderr);
    }
    fflush(stderr);
}

/* The answer's files: the `.GMO` frame's contents beside the printout when
 * the answer carries one (momwire#1488), then the printout.  A frame that
 * never closes is not an answer this engine writes, so it fails over to
 * rung 3 rather than reaching the file. */
static int write_answer(const char *printout_path, const char *data, size_t len)
{
    char gmo_path[PATH_CAP];
    size_t i;

    if (len < GMO_FRAME_START_LEN ||
        memcmp(data, GMO_FRAME_START, GMO_FRAME_START_LEN) != 0) {
        return write_whole_file(printout_path, data, len);
    }
    for (i = GMO_FRAME_START_LEN; i + GMO_FRAME_END_LEN <= len; i++) {
        if (memcmp(data + i, GMO_FRAME_END, GMO_FRAME_END_LEN) == 0) {
            break;
        }
    }
    if (i + GMO_FRAME_END_LEN > len) {
        note("the resident engine's .GMO frame never closed");
        return -1;
    }
    if (gmo_path_of(printout_path, gmo_path, sizeof gmo_path) != 0) {
        note("the .GMO path is too long");
        return -1;
    }
    if (write_whole_file(gmo_path, data + GMO_FRAME_START_LEN,
                         i - GMO_FRAME_START_LEN) != 0) {
        return -1;
    }
    return write_whole_file(printout_path, data + i + GMO_FRAME_END_LEN,
                            len - i - GMO_FRAME_END_LEN);
}

static int served(const setup_t *setup, const char *deck_path,
                  const char *printout_path)
{
    buf_t deck = {NULL, 0, 0};
    buf_t answer = {NULL, 0, 0};
    buf_t wire = {NULL, 0, 0};
    char frame_line[32];
    sock_t sock;
    int status = -1;
    const char *mode = advisories_mode();
    int timed = times_requested();
    double started = precise_seconds();

    /* The order `momwire_eznec_client.main` builds: TIMES_REQUEST, then the
     * advisories request, then EN_OPTIONAL_REQUEST, then the deck. */
    if (timed && buf_add(&deck, TIMES_REQUEST, TIMES_REQUEST_LEN) != 0) {
        note("out of memory reading %s", deck_path);
        buf_free(&deck);
        return -1;
    }
    if (strcmp(mode, "off") != 0 &&
        (buf_add(&deck, ADVISORIES_REQUEST, ADVISORIES_REQUEST_LEN) != 0 ||
         buf_add(&deck, mode, strlen(mode)) != 0 || buf_add(&deck, "\n", 1) != 0)) {
        note("out of memory reading %s", deck_path);
        buf_free(&deck);
        return -1;
    }
    if (setup->en_optional &&
        buf_add(&deck, EN_OPTIONAL_REQUEST, EN_OPTIONAL_REQUEST_LEN) != 0) {
        note("out of memory reading %s", deck_path);
        buf_free(&deck);
        return -1;
    }
    if (read_whole_file(deck_path, &deck) != 0) {
        buf_free(&deck);
        return -1;
    }
    sock = obtain(setup);
    if (sock == BAD_SOCK) {
        buf_free(&deck);
        return -1;
    }
    /* The bound on the wait is set BEFORE the deck goes out, as the Python
     * launcher does (`conn.settimeout`): macOS refuses setsockopt (EINVAL,
     * XNU's "the socket has been shutdown, no more sockopt's") on a socket
     * whose peer has already closed, and a fast server has answered and
     * closed by the time a setsockopt after the send runs.  That read as a
     * dead resident path and dropped the deck to the one-shot (momwire#2406). */
    {
        double bound = recv_timeout();
        if (set_recv_timeout(sock, bound) != 0) {
            note("cannot bound the wait for the resident engine: %s", os_error());
            close_sock(sock);
            buf_free(&deck);
            return -1;
        }
    }
    /* One buffer and one send: three small writes on the loopback-TCP path
     * would meet Nagle and a delayed ACK. */
    snprintf(frame_line, sizeof frame_line, " %lu\n", (unsigned long)deck.len);
    if (buf_add(&wire, DECK_FRAME_TAG, DECK_FRAME_TAG_LEN) != 0 ||
        buf_add(&wire, frame_line, strlen(frame_line)) != 0 ||
        buf_add(&wire, deck.data, deck.len) != 0) {
        note("out of memory framing %s", deck_path);
        close_sock(sock);
        buf_free(&wire);
        buf_free(&deck);
        return -1;
    }
    if (send_all(sock, wire.data, wire.len) == 0) {
        /* The length is the frame, so nothing is half-closed: the server
         * answers once and closes, and its close is the answer's frame.
         * The wait for it is bounded (momwire#1822), by the bound set above. */
        status = recv_to_eof(sock, &answer);
        if (status == -2) {
            note("the resident engine sent no answer in %gs (%s)", recv_timeout(),
                 RECV_TIMEOUT_ENV);
        } else if (status != 0) {
            note("the resident engine closed mid-answer");
        }
    } else {
        note("the resident engine closed while the deck was being sent");
    }
    close_sock(sock);
    buf_free(&wire);
    buf_free(&deck);

    if (status != 0) {
        buf_free(&answer);
        return -1;
    }
    if (answer.len == 0) {
        /* A server that closed without a byte is a server that died
         * mid-solve; an empty printout must never reach EZNEC as an answer. */
        note("the resident engine closed without answering");
        buf_free(&answer);
        return -1;
    }
    {
        const char *rest = answer.data;
        size_t rest_len = answer.len;
        const char *shown = NULL;
        size_t shown_len = 0;
        const char *times = NULL;
        size_t times_len = 0;
        double wrote = 0.0;
        status = split_times(&rest, &rest_len, &times, &times_len);
        if (status == 0) {
            status = split_advisories(&rest, &rest_len, &shown, &shown_len);
        }
        if (status == 0 && rest_len == 0) {
            note("the resident engine answered no printout");
            status = -1;
        }
        if (status == 0) {
            wrote = precise_seconds();
            status = write_answer(printout_path, rest, rest_len);
        }
        if (status == 0 && shown != NULL) {
            write_advisories(shown, shown_len, deck_path);
        }
        if (status == 0 && timed) {
            report_times(times, times_len, started, wrote);
        }
    }
    buf_free(&answer);
    return status;
}

/* Rung 3: the bundle's own one-shot, correct at today's speed.  Exit 0 is
 * required rather than assumed even though the engine's contract is
 * exit-0-always: an exec that never found the engine also "completes", and
 * that must fall through to rung 4 rather than pass as an answer. */
static int one_shot(const setup_t *setup, const char *deck_path,
                    const char *printout_path)
{
    char *args[10];
    int n = 0;
    proc_t child;
    int status;

    if (!file_exists(setup->engine)) {
        note("no engine at %s", setup->engine);
        return -1;
    }
    args[n++] = (char *)setup->engine;
    if (setup->named_basis) {
        args[n++] = (char *)"--basis";
        args[n++] = (char *)setup->basis;
    }
    if (setup->nec4) {
        args[n++] = (char *)"--dialect";
        args[n++] = (char *)"nec4";
    }
    if (setup->en_optional) {
        args[n++] = (char *)EN_OPTIONAL_FLAG;
    }
    args[n++] = (char *)deck_path;
    args[n++] = (char *)printout_path;
    args[n] = NULL;

    child = launch(setup->engine, args, NULL, 0, 0);
    if (child == NO_PROC) {
        return -1;
    }
    status = wait_for(child, ONE_SHOT_TIMEOUT);
    forget_process(child);
    if (status != 0) {
        note("the one-shot engine exited %d", status);
        return -1;
    }
    return 0;
}

/* The child's exit status, waiting as long as it runs (-1 if unreadable). */
static int wait_forever(proc_t child)
{
#ifdef _WIN32
    DWORD status = 0;
    if (WaitForSingleObject(child, INFINITE) != WAIT_OBJECT_0) {
        return -1;
    }
    if (!GetExitCodeProcess(child, &status)) {
        return -1;
    }
    return (int)status;
#else
    for (;;) {
        int status = 0;
        pid_t seen = waitpid(child, &status, 0);
        if (seen == child) {
            return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        }
        if (seen < 0 && errno != EINTR) {
            return -1;
        }
    }
#endif
}

/* SimNEC's streaming call, `- -` (momwire#1395, momwire#1512): decks on
 * stdin, each structure's printout on stdout as soon as its NX is read,
 * until stdin closes.  The resident protocol is one deck per connection, so
 * this is the one-shot engine run with THIS process's stdin and stdout and
 * waited for as long as SimNEC holds it -- no daemon, no timeout.  stdout is
 * the channel here, not a file, so the engine's exit status is this one's,
 * and an engine that cannot start is named on stdout with a non-zero exit
 * (0.79.1 wrote a printout to a file named "-" and exited 0, silently). */
static int streamed(const setup_t *setup)
{
    char *args[8];
    int n = 0;
    proc_t child;
    int status;

    if (!file_exists(setup->engine)) {
        printf(" ***** NEC ERROR - MOMWIRE ENGINE UNAVAILABLE - no engine at %s\n",
               setup->engine);
        return 1;
    }
    args[n++] = (char *)setup->engine;
    if (setup->named_basis) {
        args[n++] = (char *)"--basis";
        args[n++] = (char *)setup->basis;
    }
    if (setup->nec4) {
        args[n++] = (char *)"--dialect";
        args[n++] = (char *)"nec4";
    }
    args[n++] = (char *)"-";
    args[n++] = (char *)"-";
    args[n] = NULL;
    fflush(stdout);
    child = launch(setup->engine, args, NULL, 0, 1);
    if (child == NO_PROC) {
        printf(" ***** NEC ERROR - MOMWIRE ENGINE UNAVAILABLE - %s\n", g_reason);
        return 1;
    }
    status = wait_forever(child);
    forget_process(child);
    return status < 0 ? 1 : status;
}

/* Whether this program's NAME carries NEC2C_MARKER or NEC2D_MARKER: its
 * basename, lowered as `basis_of` lowers it.  A substring, as
 * `dialect_from_program_name` reads it, so `.exe` needs no stripping. */
static int names_nec2c(const char *argv0)
{
    char name[PATH_CAP];
    const char *base = argv0;
    size_t i;

    for (i = 0; argv0[i] != '\0'; i++) {
        if (argv0[i] == '/' || argv0[i] == '\\') {
            base = argv0 + i + 1;
        }
    }
    if (copy_str(name, sizeof name, base) != 0) {
        return 0;
    }
    for (i = 0; name[i] != '\0'; i++) {
        if (name[i] >= 'A' && name[i] <= 'Z') {
            name[i] = (char)(name[i] - 'A' + 'a');
        }
    }
    return strstr(name, NEC2C_MARKER) != NULL
        || strstr(name, NEC2D_MARKER) != NULL;
}

/* A NEC-2 launcher (NEC2C_MARKER or NEC2D_MARKER): the engine, one-shot, on this process's
 * stdin and stdout, told this launcher's name and handed its argv untouched;
 * the engine's exit status is this one's.  No daemon -- a NEC-2 host holds
 * one engine process for a whole run and streams decks into it, so there is
 * no per-deck launch for residency to save -- and no printout file of our
 * own: stdout is the channel, so an engine that cannot start is named there
 * with a non-zero exit, as `streamed` does. */
static int nec2c_forwarded(int argc, char **argv)
{
    static setup_t setup;
    char **args;
    proc_t child;
    int n = 0;
    int i;
    int status;

    memset(&setup, 0, sizeof setup);
    if (identify(&setup, argv[0]) != 0) {
        printf(" ***** NEC ERROR - MOMWIRE ENGINE UNAVAILABLE - %s\n", g_reason);
        return 1;
    }
    if (!file_exists(setup.engine)) {
        printf(" ***** NEC ERROR - MOMWIRE ENGINE UNAVAILABLE - no engine at %s\n",
               setup.engine);
        return 1;
    }
    args = (char **)malloc(sizeof(char *) * ((size_t)argc + 3));
    if (args == NULL) {
        printf(" ***** NEC ERROR - MOMWIRE ENGINE UNAVAILABLE - out of memory\n");
        return 1;
    }
    args[n++] = setup.engine;
    args[n++] = (char *)PROGRAM_FLAG;
    args[n++] = argv[0];
    for (i = 1; i < argc; i++) {
        args[n++] = argv[i];
    }
    args[n] = NULL;
    fflush(stdout);
    child = launch(setup.engine, args, NULL, 0, 1);
    free(args);
    if (child == NO_PROC) {
        printf(" ***** NEC ERROR - MOMWIRE ENGINE UNAVAILABLE - %s\n", g_reason);
        return 1;
    }
    status = wait_forever(child);
    forget_process(child);
    return status < 0 ? 1 : status;
}

/* Rung 4: the file is the only channel there is.
 *
 * Without the engine there is no header echo, and EZNEC may reject a
 * stampless printout as stale -- but a named refusal that MIGHT reach the
 * user beats an absent file, which certainly reads as a broken install.
 * CRLF because every other printout this bundle writes has it. */
static void last_ditch(const char *printout_path, const char *reason)
{
    char line[REASON_CAP + 96];
    int written = snprintf(line, sizeof line,
                           " ***** NEC ERROR - MOMWIRE ENGINE UNAVAILABLE - %s\r\n",
                           reason);
    if (written < 0) {
        return;
    }
    if (write_whole_file(printout_path, line, strlen(line)) != 0) {
        /* No printout channel either: stdout is the last one, never a silent
         * exit 0 (momwire#1488). */
        printf("%s %s\n", ARGUMENT_ERROR_INPUT, printout_path);
        printf("NEC ERROR - MOMWIRE ENGINE UNAVAILABLE - %s\n", reason);
    }
}

/* `momwire_eznec_client.probe_version`: the name this program's own name
 * selects -- `momwire-nec42[-<basis>]` or `momwire-nec5[-<basis>]`, by
 * `basis_of`'s rules -- so a renamed copy still names itself as ours. */
static void print_version_line(const char *argv0)
{
    char basis[PATH_CAP];
    int nec4 = 0;
    int named = basis_of(argv0, basis, sizeof basis, &nec4);
    const char *stem = nec4 ? "momwire-nec42" : "momwire-nec5";

    if (named && basis[0] != '\0') {
        printf("%s %s-%s [%s] %s\n", nec4 ? "NEC42" : "NEC5", stem, basis,
               LAUNCHER_MODES, VERSION_FULL);
    } else {
        printf("%s %s [%s] %s\n", nec4 ? "NEC42" : "NEC5", stem, LAUNCHER_MODES,
               VERSION_FULL);
    }
}

/* KEY_ELEMENTS_FLAG: the key's elements, NUL-terminated each, on stdout. */
static int print_key_elements(const char *argv0)
{
    static setup_t probe;
    buf_t material = {NULL, 0, 0};

    memset(&probe, 0, sizeof probe);
    if (identify(&probe, argv0) != 0 ||
        key_material(probe.engine_key, probe.nec4, probe.named_basis, probe.basis,
                     &material) != 0) {
        buf_free(&material);
        fprintf(stderr, "%s\n", g_reason);
        return 1;
    }
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    fwrite(material.data, 1, material.len, stdout);
    fflush(stdout);
    buf_free(&material);
    return 0;
}

int main(int argc, char **argv)
{
    static setup_t setup;
    static char stdin_deck[PATH_CAP];
    static char stdin_printout[PATH_CAP];
    const char *deck_path;
    const char *printout_path;
    int en_optional = 0;

    /* Rule 1 in both directions: EZNEC reads the printout and nothing else,
     * so every path below returns 0 -- including the two argument faults,
     * which print what the real engine prints and write no file because
     * there is no output path to write one to. */
    if (argc >= 1 && names_nec2c(argv[0])) {
        /* Not EZNEC's contract at all: nec2c's, stdout and the exit status
         * included (momwire#2059). */
        return nec2c_forwarded(argc, argv);
    }
    if (argc == 2 && strcmp(argv[1], "-version") == 0) {
        print_version_line(argv[0]);
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], KEY_ELEMENTS_FLAG) == 0) {
        return print_key_elements(argv[0]);
    }
    if (argc < 2) {
        /* 4nec2's form (momwire#1488): the two paths on stdin, for either
         * slot's name (momwire#1592) and a stdin that is not a terminal.
         * Otherwise, and when a name is missing, the same argument errors as
         * the command line. */
        int got;
        if (stdin_is_terminal()) {
            printf("%s\n", ARGUMENT_ERROR_INPUT);
            return 0;
        }
        got = stdin_path(stdin_deck, sizeof stdin_deck);
        if (got != 1) {
            printf("%s\n", ARGUMENT_ERROR_INPUT);
            return 0;
        }
        got = stdin_path(stdin_printout, sizeof stdin_printout);
        if (got != 1) {
            printf("%s\n", ARGUMENT_ERROR_OUTPUT);
            return 0;
        }
        deck_path = stdin_deck;
        printout_path = stdin_printout;
        en_optional = 1;
    } else if (argc != 3) {
        printf("%s\n", ARGUMENT_ERROR_OUTPUT);
        return 0;
    } else if (strcmp(argv[1], "-") == 0 && strcmp(argv[2], "-") == 0) {
        /* The engine's path and the basis are what the stream needs; a
         * runtime directory `plan` cannot make is the daemon's problem, and
         * no daemon is involved here. */
        memset(&setup, 0, sizeof setup);
        (void)plan(&setup, argv[0]);
        return streamed(&setup);
    } else {
        deck_path = argv[1];
        printout_path = argv[2];
    }

#ifdef _WIN32
    {
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            note("winsock is unavailable");
        }
    }
#else
    /* A daemon that dies mid-send must reach the ladder, not kill this
     * process: without this the write to a half-closed socket is a SIGPIPE
     * and rung 3 never runs. */
    signal(SIGPIPE, SIG_IGN);
#endif

    memset(&setup, 0, sizeof setup);
    setup.en_optional = en_optional;
    if (plan(&setup, argv[0]) == 0 && served(&setup, deck_path, printout_path) == 0) {
        return 0;
    }
    if (one_shot(&setup, deck_path, printout_path) == 0) {
        return 0;
    }
    last_ditch(printout_path, g_reason);
    return 0;
}
