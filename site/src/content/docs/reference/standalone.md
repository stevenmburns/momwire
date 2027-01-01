---
title: "The standalone executables"
description: momwire's nec5-razor2p and nec5-bs2 engines as native programs with no Python in them — downloads for Linux, Windows and macOS, which program to run, and how to set the thread count.
---

Each release since 0.79 carries two of momwire's NEC-5 engines as native
programs with no Python in them: **nec5-razor2p** (what the Python command
`momwire-nec5-razor2p` answers) and **nec5-bs2**, the default degree-2 B-spline
formulation (what `momwire-nec5-bs2` answers). They read a NEC-5 deck
and write the same printout the Python engines write. Nothing needs
installing: no Python, no pip, no momwire.

Each takes the forms the licensed console engine takes:

```bash
momwire-nec5-razor2p-linux deck.nec deck.out   # EZNEC's and SimNEC's form
momwire-nec5-razor2p-linux - - < chain.nec     # SimNEC's streaming form
momwire-nec5-razor2p-linux -version
```

The `-version` line names the Python command the program stands in for,
then `-standalone` and the build that answered (`avx2` or `sse2`; `legacy`
on macOS), so SimNEC's `NECVersion` row and the `CM version` card it puts on
each deck tell the two apart:

```text
NEC5 momwire-nec5-razor2p-standalone-avx2 [sb] 0.87.1    this program
NEC5 momwire-nec5-razor2p [sb] 0.87.1                    the Python command
```

To use one from SimNEC or EZNEC, point the NEC-5 engine setting at the
program, inside its unpacked folder. A deck an engine does not serve yet is
refused in the printout by name (`not served by this build: ...`), and the
Python command serves it. 4nec2's `GA`, `GH`, `GM`, `GX`, `GS` and `PT` cards
are served by the executables too (momwire#1669). The other formulations stay
Python.

## Downloads

All of them are assets on the latest
[GitHub release](https://github.com/stevenmburns/momwire/releases/latest).

| platform | asset | status |
| --- | --- | --- |
| Linux, 64-bit x86 | [`momwire-nec5-linux-x86_64.tar.gz`](https://github.com/stevenmburns/momwire/releases/latest/download/momwire-nec5-linux-x86_64.tar.gz) | released |
| Windows 10/11 and 7 SP1, 64-bit x86 | [`momwire-nec5-windows-x64.zip`](https://github.com/stevenmburns/momwire/releases/latest/download/momwire-nec5-windows-x64.zip) | preview, signed |
| Windows 10/11, 64-bit x86, one file per engine | [`momwire-nec5-windows-x64-single.zip`](https://github.com/stevenmburns/momwire/releases/latest/download/momwire-nec5-windows-x64-single.zip) | preview, signed, on releases that list it |
| macOS 14 or later, Apple silicon | [`momwire-nec5-macos-arm64.tar.gz`](https://github.com/stevenmburns/momwire/releases/latest/download/momwire-nec5-macos-arm64.tar.gz) | preview, unsigned |

**Linux.** The tarball holds one program per engine,
`momwire-nec5-razor2p-linux`, `momwire-nec5-bs2-linux` and the NEC-4.2 two
below, each carrying an avx2 and an sse2 build that it picks between when it
starts, by processor, as the Windows programs do. Point SimNEC at the
program. Up to 0.101.1 each engine was a `sh` picker beside a `-linux-avx2`
and a `-linux-sse2` build; those names remain for now as hard links to the
same program, each running the build its name names and saying so on line 2
of the printout. They need glibc 2.28 or newer (RHEL/Alma 8, Debian 10,
Ubuntu 18.10 and later); everything else is built in.

```bash
tar -xzf momwire-nec5-linux-x86_64.tar.gz
cd momwire-nec5-linux-x86_64
./momwire-nec5-razor2p-linux -version
./momwire-nec5-bs2-linux deck.nec deck.out
```

**NEC-4.2, Linux (preview).** From 0.83.0 the Linux tarball also holds
`momwire-nec42-sinusoidal-linux`, what the Python command
`momwire-nec42-sinusoidal` answers for EZNEC's and SimNEC's NEC-4.2 slot,
carrying its avx2 and sse2 builds as the others do. Point the NEC-4.2 engine
setting at it. Its printout is the Python command's byte for byte except
the two measured-time lines (`FILL= ... SEC.` and `RUN TIME =`). It serves
buried wires below a Sommerfeld ground (wholly below it, joined to the wires
above through a crossing junction, or beside them with no junction, as a
raised antenna over a separate buried counterpoise is) and a GD far-field
ground. As a preview it still refuses by name buried wires beside raised
ones with no crossing junction when the wires carry more than one radius,
and an insulated wire (IS); the Python command serves those decks.

**NEC-4.2 default engine, Linux (preview).** The Linux tarball also holds
`momwire-nec42-linux`, what the Python command `momwire-nec42` (the NEC-4.2
slot's default, nec42-bs2) answers, carrying its avx2 and sse2 builds as the others do.
Its printout is the Python command's byte for byte except the two
measured-time lines. It does not serve a near field over a buried wire or
at a point in the soil, and says so ("not served by this build"); the Python
command serves both (momwire#1659). As a preview
it still refuses by name an insulated wire (IS), which the Python command
serves.

**Windows (preview).** The zip holds `momwire-nec5-razor2p.exe` and
`momwire-nec5-bs2.exe`. Each carries an avx2 and an sse2 build and picks the
one your processor can run when it starts. A `win7` folder holds the same two
programs beside the runtime Windows 7 SP1 needs. The programs are signed with
momwire's certificate. The DLLs they load ship beside them, so keep each
folder together. Up to 0.96.0 each engine came as an `-avx2` and an `-sse2`
program; those names are deprecated. They still ship at the top of the zip
(not in `win7`, which carries the new names only), as copies that run the
build they name (an `-sse2` name runs sse2 on any processor) and end line 2
of the printout in `(renamed from momwire-nec5-bs2-sse2)` or the like, and
will be removed in a later release.

**Windows, one file per engine (preview).** A release that lists
`momwire-nec5-windows-x64-single.zip` among its assets carries it beside that
zip, which stays the default. It holds `momwire-nec5-razor2p.exe` and `momwire-nec5-bs2.exe`,
built with GCC. Each file carries an avx2 and an sse2 build and picks the one
your processor can run, with no DLLs beside it. Its `-version` line ends the
build's name in `-ucrt64`, so a deck shows which zip answered. It needs the
Universal C Runtime: Windows 10 and 11 include it, and on Windows 7 SP1 or 8.1
install KB2999226 or a Visual C++ 2015 or later redistributable. Its speed
differs from the default zip's from deck to deck, in both directions.

**macOS (preview).** One build of each engine,
`momwire-nec5-razor2p-macos` and `momwire-nec5-bs2-macos`, using the
system's Accelerate library, with nothing beside them. They are ad-hoc
signed only: no Developer ID and no notarisation. Fetched with `curl` and
unpacked with `tar`, they carry no quarantine flag and run as they are:

```bash
curl -LO https://github.com/stevenmburns/momwire/releases/latest/download/momwire-nec5-macos-arm64.tar.gz
tar -xzf momwire-nec5-macos-arm64.tar.gz
cd momwire-nec5-macos-arm64
./momwire-nec5-razor2p-macos -version
```

A copy downloaded through a web browser is quarantined, and macOS refuses
to open it until the flag is cleared from the whole folder:

```bash
xattr -dr com.apple.quarantine momwire-nec5-macos-arm64
```

## Which program to run

- **avx2 or sse2.** The avx2 build needs a processor with AVX2 and FMA
  (Intel from Haswell on, apart from some Celeron and Pentium models; AMD
  from Excavator on, and every Ryzen). The sse2 build runs on any 64-bit x86
  processor, only more slowly. On Linux and Windows each program carries
  both builds and chooses for itself. A deprecated `-avx2` name on a
  processor without AVX2 does not crash: it refuses each deck in the
  printout and says why.
- **Windows 10/11 or Windows 7.** On Windows 10 or 11 use the programs at
  the top of the zip. On Windows 7 SP1 use the `win7` folder; it carries
  Microsoft's Universal C Runtime for Windows 7, and its programs also run
  on Windows 10 and 11.
- **nec5-razor2p or nec5-bs2.** The same choice as between the Python engines: see
  [Choosing the formulation](/reference/eznec-nec5/#choosing-the-formulation).

## How they differ from the EZNEC drop-in

The drop-in, [`momwire-windows.zip`](/reference/eznec-nec5/#setting-it-up),
is the way to run momwire in EZNEC's, SimNEC's or 4nec2's NEC-4.2 engine slot
on Windows, as a NEC-2 engine (`momwire-nec2c.exe` and
`momwire-nec2c-sinusoidal.exe` for SimNEC's NEC-2 setting and nec2c's command
line, `momwire-nec2d.exe` and `momwire-nec2d-sinusoidal.exe` for 4nec2's; the
same engines `pip install momwire` installs under those names), and for any
deck or formulation a standalone program does not serve; in the NEC-5 slot
either one works. There
is no standalone NEC-2 program. The two are built for different launch
patterns:

- A standalone program is **a new process per run**, with no Python to
  start, so it answers the first run of a session quickly.
- The drop-in keeps **a resident engine** that the first run starts and
  later runs reuse (see [Launch economics](/reference/eznec-nec5/#launch-economics)).
  Its first run pays that start-up. Its warm runs are slower than the
  standalone program's: on Windows, about 20 % on large razor2p decks and
  a few per cent on large B-spline decks. [Which momwire to run on
  Windows](/reference/windows/) has the measurements. Its NEC-2 engines are
  the exception: SimNEC streams a whole run's decks into one engine process,
  so they start the engine once per run and keep nothing resident between
  runs.

SimNEC's streaming call (`- -`, decks on stdin separated by `NX`, printouts
on stdout) works with the standalone programs: one process answers the
whole chain.

## Threads

Unless told otherwise, each run picks its own thread count from the size
of the deck: one thread for a small deck, a few for a middling one, and one
per physical core for a large one. It never uses more threads than the
machine has physical cores. The environment variable `MOMWIRE_THREADS` fixes
the count for every deck.
The Python engines follow the same rule; their order of precedence among the
thread variables is [on the EZNEC page](/reference/eznec-nec5/#threads).

- **Many independent runs** (a sweep split into separate decks, a batch of
  designs): set `MOMWIRE_THREADS=1` and run as many at once as the machine
  has physical cores. Never run more threads in total than physical cores.
- **One very large deck** (a free-space deck of roughly 4000 segments or
  more) wants every core for itself: leave `MOMWIRE_THREADS` unset and run
  it alone.
- **A chain of related decks**: stream it through one process (`- -`)
  rather than launching the program once per deck.

## The B-spline degree

nec5-bs2 and nec42-bs2 are degree-2 B-splines unless told otherwise. The same
program also answers at degree 1 and degree 3, as the Python engines
`momwire-nec5-bs1` and `momwire-nec5-bs3` (and their `nec42` twins) do. Say
which on the command line:

```bash
./momwire-nec5-bs2-linux --basis bs1 deck.nec deck.out
```

or, for a host that passes two file names and nothing else (EZNEC), in the
environment:

```bash
export MOMWIRE_BSPLINE_BASIS=bs3
```

- The values are `bs1`, `bs2` and `bs3`. The command line wins over the
  variable, and with neither the answer is bs2's.
- The second line of the printout and the `-version` line name the degree
  that answers: `momwire-nec5-bs1-standalone-avx2`. The program's own file
  name does not change.
- Any other value is refused: the printout says so where its answer would
  be, and `-version` fails.
- Only these two programs read the variable. nec5-razor2p and
  nec42-sinusoidal have no degree, and the Python engines take theirs from
  the name they are run by.

Degrees 1 and 3 are for checking convergence: three answers that agree are
evidence that the mesh is fine enough. They differ from bs2 in two corrections it makes: the
exact thin-wire kernel, which bs2 turns on where segments are short and fat,
and the correction for bends that follows it, run on bs2 alone. So on such a
deck the three differ by more than the degree.

## Fill reuse

Set `MOMWIRE_X_PAIR_REUSE=1` to fill each class of repeated segment pairs
once and copy the result to the rest. It is the same switch the Python
drop-ins take, and every program here accepts it: nec5-razor2p,
nec42-sinusoidal and nec2c-sinusoidal run their own engine's reuse
(nec2c-sinusoidal under the extended kernel, an `EK` card, only), and
nec5-bs2 and nec42-bs2 run bs2's reuse, as the bs2 drop-ins do. It is off
by default, and it moves Z far below the printed digits. It pays where one geometry is solved many times; if it is slower on
your deck, turn it off.
[Pair reuse within one fill](/reference/portal-usage/#pair-reuse-within-one-fill)
has the details.

A deck can turn reuse on for itself with a comment card,
`CM momwire: pair_reuse`, which every program here reads as the variable set
to `1` for that deck alone; `MOMWIRE_X_PAIR_REUSE=0` still turns it off.
These programs take no other pragma: a `CM momwire: rotational_symmetry`
card is ignored and noted on line 2. See
[Turning a feature on in the deck](/reference/portal-usage/#turning-a-feature-on-in-the-deck).

## Junction constraints

nec5-bs2 and nec42-bs2 eliminate one wire end per junction before they
factor the matrix, as the `bs2` drop-ins do: on by default since 2026-11-28,
and much faster on junction-dense decks. `MOMWIRE_X_KCL_NULLSPACE=0` turns
it off; nec5-razor2p accepts the variable and has nothing to eliminate. See
[Junction constraints on `bs2`](/reference/portal-usage/#junction-constraints-on-bs2).

## The above-ground rule on a crossing deck

nec5-bs2 and nec42-bs2 fill a crossing deck's above-ground pairs with the
per-pair rule they use when nothing crosses, as the `bs2` drop-ins do: on by
default since 2026-12-08, because the older fixed order was up to a few
percent off the converged input impedance over a buried radial field.
`MOMWIRE_X_CROSSING_ABOVE_RULE=0` gives the older answer; nec5-razor2p
accepts the variable and does not use it. See
[The above-ground rule on a crossing deck](/reference/portal-usage/#the-above-ground-rule-on-a-crossing-deck-bs2).

## Where the time goes

For measured run times against the licensed NEC-5 console engine, see
[Speed against NEC-5](/reference/speed-vs-nec5/).

Set the environment variable `MOMWIRE_TIMES=1` to see how long each part of
a run takes. It is off unless you set it, and it changes no result. With it
set, two things change:

- The printout's timing lines carry measured seconds, in the places NEC-5
  prints them: `FILL=` and `FACTOR=` under `- - - MATRIX TIMING - - -` for
  each run that solves a matrix, and `RUN TIME = ... SEC. (WALL CLOCK)` at
  the end. Without the variable momwire prints zeros there, and none of the
  lines below.
- The printout also carries what a timed NEC-5 build prints. At the top is
  the environment in effect: `MOMWIRE_THREADS`, `OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, the threads the fill and the factor actually ran
  on, the build (`avx2`, `sse2`, ...), `MOMWIRE_BELOW_ANCHORS` and the ground
  table cache's folder (or `OFF`). Under each MATRIX TIMING come the run's
  phases:

```text
                        FILL=    0.053 SEC.,  FACTOR=    0.001 SEC.
                        GROUND TABLES=    0.010 SEC.  (BUILT 4, FROM DISK CACHE 0, ANCHOR-BLENDED 1)
                        FILL: 53 msec (4 threads) FACTOR: 1 msec (4 threads)
                        SOLUTION (PORTS+CURRENTS+POWER)=    0.000 SEC.
                        RADIATED FIELD (RP)=    0.000 SEC.
                        NEAR FIELD (NE/NH)=    0.000 SEC.
```

  `GROUND TABLES` counts the Sommerfeld tables used since the previous run:
  how many were computed, how many came from the disk cache, and how many
  were interpolated from anchor tables.
- Each answer writes one `times:` line on standard error, with every stage
  in milliseconds:

```text
times: route=cxx threads=4 runs=1 start_ms=2.378 load_ms=0.000 seam_ms=0.478 ground_ms=9.752 fill_ms=50.326 factor_ms=1.209 rp_ms=0.022 near_ms=0.000 run_ms=0.062 printout_ms=0.371 write_ms=0.067 other_ms=0.195 total_ms=64.860 ground_built=4 ground_disk=0 ground_blended=1
```

| key | what it counts |
|---|---|
| `start_ms` | from the operating system starting the program to its first line of code (the standalone programs) |
| `load_ms` | loading Python and momwire (the Python engines, and a standalone program's fallback) |
| `seam_ms` | reading the deck and building the structure |
| `ground_ms` | the Sommerfeld ground tables; `ground_built`, `ground_disk` and `ground_blended` count tables computed, read from the disk cache, and interpolated from others |
| `fill_ms`, `factor_ms` | the matrix fill, and the LU factorisation and solve |
| `rp_ms`, `near_ms`, `run_ms` | the radiation pattern, the near fields, and the rest of each run (currents, power) |
| `printout_ms`, `write_ms` | writing the printout's text, and writing the file |
| `other_ms`, `total_ms` | what no stage claims, and the whole; the stages and `other_ms` add up to `total_ms` |

The keys are always present and always in this order, so a script can split
on spaces and `=`. A stage the run does not have reads 0. In SimNEC's
streaming form each structure writes its own line. On Linux `start_ms` is
only good to about 10 ms, which is how finely the system records when a
program started.

`FILL=` leaves out the ground tables, which `ground_ms` reports. They are
built the first time a ground is used and kept in a disk cache afterwards,
so the first run on a soil can be much slower than the next.

To time runs that SimNEC or EZNEC starts, set the variable on the command
line that starts that program, so that the engine inherits it. On a Mac:

```bash
MOMWIRE_TIMES=1 /Applications/SimNEC.app/Contents/MacOS/SimNEC
```

On Windows, type `set MOMWIRE_TIMES=1` in a Command Prompt and start the
program from that same window. The printout's timing lines then show in the
program's NEC output, and the `times:` lines go to the terminal you started
it from, if the program passes the engine's standard error through.

The Python commands (`momwire-nec5-razor2p`, `momwire-nec5-bs2` and the
others) honour the same variable and write the same line. On those, warm
runs answered by the resident engine report `route=resident`, and
`other_ms` includes starting or reaching that engine.
