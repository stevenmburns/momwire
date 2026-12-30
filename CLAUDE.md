# momwire — working notes for Claude Code

Scope: things that are easy to get wrong here and are not obvious from the
code. Deliberately not a codebase tour.

## Dev flow: new work is an opt-in feature with a REACH

Since 2026-11 (rollout #1828–#1838), new numerical work starts as an
opt-in feature, in Linux Python first, and is certified outward one support
level at a time. Exe ports, other platforms and perf checks catch up when the
feature is PROMOTED, not on the PR that adds it. Do not hold a reach-1 PR to
the old per-PR bars.

Where it lives:
- `support/hierarchy.toml`: ten levels, in order of who runs them, from
  `ak-linux-avx2` (the hosted app) down to the NEC-4.2 sinusoidal exes. It
  holds the order only.
- `src/momwire/_features.py`: each feature's reach, its env variable
  `MOMWIRE_X_<NAME>`, its kwarg and its kind.
- `tests/test_stable_path_tripwire.py`: holds the flag-off bytes.
- `required`: chooses each PR's checks.
- `scripts/nightly/`: the Skylake nightly.

**The one global rule: with every flag at its default, the stable path is
byte-identical.**
- The tripwire holds 198 printouts across all engines and dialects, including
  NEC-4.2, ground and buried. It runs in the Linux default lane, avx2 only.
  Every `MOMWIRE_X_*` variable is unset there, so a default-on feature (below)
  is ON in it.
- A PR that moves a golden on purpose is a STABLE change, not an experimental
  one. It regenerates with `python scripts/golden_printouts.py --corpus stable`
  and says why in its body.

**Flag on, a feature is gated only by levels 1..reach.**
- A reach-1 feature needs Linux avx2 and nothing else. Do not port it to C++,
  run sse2 or T4 audits, or time it on Skylake for that PR.
- Exe parity before merge, exe never slower than Python, and the slow lane run
  on base and on the change for numeric C++ all apply when reach is RAISED.
- Promotion means raising `reach` in `_features.py` in its own PR. That PR then
  selects the new level's jobs.

**Default-on is a second, separate promotion: `default=True`.**
- Reach says where a feature is certified; `default` says whether it runs
  unasked. They are different decisions. Default-on is Steve's call, recorded
  in the entry's comment, in its own PR.
- A default-on feature is ON wherever it is certified (levels 1..reach) unless
  its keyword is False or its variable is set to a value that is not on
  (`MOMWIRE_X_<NAME>=0`). Outside its reach its default is off, so a native one
  never refuses unasked. The nec42-sinusoidal exe is level 10, past reach 9.
- The bar (`tests/test_features_registry.py`): reach covers every Python and
  drop-in level (>= `macos`, 5), declared `drift` <= `DEFAULT_DRIFT_MAX` (1e-6,
  under a five-figure printout), and `offer` with a kwarg, so a front end can
  say no. One exception to the drift bar: a feature that CORRECTS the
  default answer (`corrects=<issue>`, the issue that measured the off route
  unconverged) declares the off route's error as its drift, past the bar by
  design. It is never a pragma. Steve's call, with the convergence evidence
  in the entry. Reach == DEEPEST is NOT required. `stable` (reach == DEEPEST) stays
  a certification fact and is not the switch, because a feature whose route
  does not exist at the deepest level (the #1860 levers on the
  nec42-sinusoidal exe) could never reach it honestly.
- **Fully promoted before the flip** (Steve, 2026-12-26: "it needs to be fully
  ported before we do the default flip. That should probably be a general
  rule"). Before `default=True`, reach covers EVERY level whose engine carries
  the feature's route, executables included: a bs2 feature reaches nec42-bs2
  (9), a razor2p one the nec5 executables (8). Reach 5 is the floor, not the
  bar. A Python-only route is ported to the executables first, then promoted,
  then flipped, each its own PR. Why: a default-on feature the executable
  lacks makes one deck answer differently by install, and turns the
  nightly's exe == Python check red. Levels with no route for the feature
  (the nec42-sinusoidal and nec2c executables for a bs2 or razor2p feature)
  are not owed it. The one exception that predated the rule,
  `crossing_cheb` (default-on at reach 8, which the nec42-bs2 executable
  ran without), was closed by raising its reach to 9 (momwire#2513,
  2026-12-27), not by copying it.
- Line 2 names only the features that are on where their default is off. So a
  default-on feature is never stamped, whether on or explicitly off. With the
  default-on ones explicitly off, the printout is the one from before their
  promotion.
- The exes do the same (`EXE_FEATURES`' third field). A warm launcher server
  keys an explicit off (`feature=<name>=off`, `momwire_serve_client`), not an
  explicit on.
- Promoting moves goldens wherever the feature changes digits: regenerate
  with `--corpus stable` and give each moved one's lever and measured |dZ|/|Z|.
- Today: #1860's `factored_columns` and `height_sheet_recal` (2026-11-15),
  and bs2's `kcl_nullspace` (#1898, 2026-11-28, momwire#2187; reach 9).
  `crossing_table` (drift 5e-3 since #1957) stayed opt-in and was retired
  in 0.110.0 (#1878, below).
  `crossing_above_rule` (#1860 B1) since 2026-12-08 (momwire#2298), the first
  `corrects` promotion: bs2's q = 6 crossing route was 5e-3 to 5e-2 off on
  radial fields, and B1 is converged. Held back on 11-15 when it was
  thought a drift-free speed-up (the WA7ARK EFHW moved 1.28e-6: that was
  q = 6's error). `crossing_cheb` (#1173; reach 9 since 2026-12-27,
  momwire#2513) since 2026-12-09, the
  one default with a SIZE SCOPE: a crossing fill builds its table only at
  `ni_eval::CROSSING_CHEB_MIN_NODE_PAIRS` quadrature-node pairs or
  `CROSSING_CHEB_MIN_PLANE_PAIRS` pairs on segments meeting the plane
  (`_near_interface_eval.h`, with the timing that set both), and under both
  is the shipped route bit for bit. The nec42-bs2 executable runs it by
  default as the Python NEC-4.2 drop-in does: the launcher's bytes on a
  crossing deck over the scope.

  `bend_exact_kernel` (#2494 / #2497, reach 9) since 2026-12-27, the second
  `corrects` promotion, and the first flipped under "fully promoted before
  the flip": ported to the bs2 and razor2p executables (#2514, #2515), then
  reach 9 (#2516), then the default. It adds the exact ring kernel on near
  non-coaxial fat pairs (bends, arcs, helices), on bs2 and razor2p; a deck
  with no such pair is unchanged bit for bit, and `=0` is the route before
  it, bit for bit. Its `drift` (razor 0.45, bspline 0.3) is the off route's
  measured error at the default census (72/54/72 decks moved on
  nec5-bs2/nec42-bs2/nec5-razor2p), not a bound on the corrected answer.

**Retirement is a third, separate step: the flag itself goes.**
A default-on feature still carries its off path, its `MOMWIRE_X_<NAME>`
variable, its kwarg and its registry entry. Retiring deletes them. The
`RETIRED` registry shape exists (first exercised: `crossing_table`, 0.110.0,
an opt-in; see the opt-in rule at the end of this section); the
`retiring` field is not yet written: the first deprecation adds it.
- `RETIRED` (`_features.py`) is a read-only mapping, name -> `Retired`:
  the release and issue that retired it, `answer` (what every caller now
  gets: False for an opt-in, True for a default-on), `path` (the notice's
  words for what is used instead), `env` and `kwarg`.
  - Every registry query answers it without a KeyError. `bind` accepts the
    kwarg and binds nothing (deferring it is a TypeError naming it
    retired). `enabled` / `default_on` return `answer`; `requested` returns
    None when nothing asked, else `answer`. `check` has nothing to refuse.
    `certified` / `_certified_as_run` are True (the default path runs
    everywhere); `honours` / `withheld` False; `family` None. `active` and
    `stamp` never see it, so line 2 never names it as a feature (a deck's
    `CM momwire: <name>` card still reads "(pragma ignored: ...)", as any
    name that is not a pragma feature does).
  - A request for the deleted path (a value other than `answer`) gets
    `RETIRED_NOTE`, one line; a request for `answer` is quiet. Where:
    - library callers: a `FutureWarning` (the kwarg each time; the
      variable once a process, `take_retired_env_notes`);
    - the Python drop-in launchers: the shell's own line on the real
      stderr, whatever `MOMWIRE_ADVISORIES` says (`_shell._advisories_routed`,
      once a process; it takes the FutureWarning's place);
    - the exes: skip the variable instead of exiting 2 (`RETIRED_FEATURES`,
      generated into `standalone/exe_features.h`) and print the line;
    - the warm server: both clients list it in `FEATURE_RETIRED` and leave
      it out of the key, so the call reaches the server every other call
      does. The server warns only from the environment it was spawned
      with, so the Python thin client (`momwire_eznec_client`) prints the
      note itself after a served answer (`RETIRED_NOTES`, restated). The
      C client (the Windows EZNEC drop-in) does not print it: EZNEC reads
      neither stderr nor the exit code there. Mixed-case spellings on
      Linux are not read at all, by either side.
- What it costs, and why it has its own bar:
  - The off path is a built-in check: with it explicitly off, the printout
    is the pre-promotion one. That is how a drift claim is re-measured and
    a feature ruled out while debugging. Retired, that check is gone for
    good.
  - Callers pass the kwarg, the variable or the warm server's
    `feature=<name>=off`. None of them may start failing.
  - antennaknobs derives its checkboxes from this registry, so the box
    disappears and its optionSpec fixtures move.
- The bar: the feature has been default-on for at least two releases, with
  the nightly and every pre-tag sweep clean and no bug traced to it. Its
  reach covers every level where its route exists. Retiring is Steve's call,
  recorded in the entry's comment, like default-on.
- Deprecate for one release first. The entry carries `retiring="<release>"`,
  the release that removes it, so a front end can show it locked on and say
  when it goes. The kwarg and the variable still work; turning it off prints
  a one-line notice naming that release.
- Before the off path is deleted, measure it: in the last build that has
  both, |dZ|/|Z| on against off over the stable corpus and the pre-tag
  sweep's decks. Record the worst, and which deck, in the retirement PR.
  That is the last time the number can be taken.
- Then retire it in its own PR:
  - Delete the off path and the entry.
  - Move the name to `RETIRED`, which accepts the kwarg, `MOMWIRE_X_<NAME>`
    and `feature=<name>=off`, so an old caller or deck never fails. An
    explicit off is not silent: it prints a one-line notice that the
    feature was retired in that release and the option is ignored, because
    the answer is the on path's whatever the caller asked. An explicit on
    is accepted quietly.
  - Remove it from `EXE_FEATURES`.
  - The goldens must not move. They are generated at the default, which
    already took the on path, so this catches only code the off path
    shared with the on path. It is a tripwire, not the proof that retiring
    was safe: that proof is the on-against-off number above. A golden that
    moves means the off path was not dead: stop and find out why.
- antennaknobs follows at each step. The pin PR that adopts the deprecating
  release reads `retiring` and shows the checkbox locked on, with the
  release named in its hover. The pin PR that adopts the retiring release
  regenerates the derived fixtures and drops the name from the hand-kept
  fallback tables (`_FALLBACK_SWITCHES`, `_FALLBACK_FEATURE_SPECS`).
- First candidates: `factored_columns` and `height_sheet_recal`, default-on
  since 0.94.0. Eligible after 0.95.0; deprecate in 0.96, retire in 0.97.
- **Retiring an OPT-IN feature is the mirror image.** The retired path is
  the ON path, and every caller gets the default (off) answer.
  - Delete the on path (its code, its C++ and its build entries), the
    entry, its `EXE_FEATURES` row and its tests of the path's behaviour.
  - Add it to `RETIRED` with `answer=False`. The kwarg,
    `MOMWIRE_X_<NAME>` and the warm server's key are still accepted. An
    explicit ON is not silent: one line, "<name> was retired in <release>
    (momwire#<issue>); the option is ignored and <path> is used". An
    explicit off is quiet.
  - No deprecation release first: nobody gets the on path by default, so
    no default answer changes. Steve's call, in the entry's comment or the
    issue, as for any retirement. Retire in the next minor.
  - Measure on against the default in the last build that has both, and
    record the worst in the retirement PR: that is the last time it can
    be taken.
  - The goldens must not move: they are generated at the default, which
    is off. A moved golden means the on path leaked into the default:
    stop and explain.
  - antennaknobs follows at its pin bump: the checkbox disappears with the
    entry, and its optionSpec fixtures move.
  - First exercised: `crossing_table`, 0.110.0 (momwire#1878, Steve
    2026-12-18). The last measurement against exact: a ~1e-3 floor that
    mesh refinement does not lower (d4_slant / bs2 at mesh x9: 1.1e-3 at
    lambda/100, 7.0e-4 at lambda/800), against `crossing_cheb`'s 6.3e-10.

**Outside its reach, a feature acts by its kind.**
- `kind="python"` (a route over kernels that already shipped) runs, and
  printout line 2 gains ` +a+b uncertified on this platform`.
- `kind="native"` (new C++ or a new numerical path) refuses with
  `FeatureNotCertified`.
- An exe runs only the features its C++ route carries (`EXE_FEATURES` in
  `standalone/momwire_razor2p.cpp`, the table to read for what that is
  today) whose reach covers its level, and names them on line 2 as Python
  does. Any other `MOMWIRE_X_*` variable set on, or a legacy alias such as
  `MOMWIRE_RAZOR_CXX`, makes one exit 2 with a sentence before it reads a
  deck; set to "0" it is accepted. A deck's `CM momwire:` card for a feature
  it does not run is not refused: line 2 names it as ignored (momwire#2155).
- `pair_reuse` is one switch, and each executable runs its own route's
  reuse under it. It has no per-family spellings (`MOMWIRE_X_OFFSET_REUSE`
  and `MOMWIRE_X_RAZOR_PAIR_REUSE` went in 0.100.0). Line 2 names the
  whole only.
- A CERTIFICATION build (CMake `MW_EXE_CERTIFY=<name>`, `EXE_CERTIFYING` in
  the same file, momwire#1911) also runs a carried feature past its reach, so
  the exe's own bytes can be gated against Python's before the reach is
  raised. No release build sets it, and no feature uses it today: the CMake
  loop and the table are kept, empty, for the next one. feed_break
  (momwire#2407), bend_exact_kernel (#2494) and crossing_cheb (#2513) used it
  until each reached 9. A certification build keeps a DEFAULT-ON feature it
  carries when asked on (#2513: before that, crossing_cheb's built no table).
- The word Python in that sentence is printed through `P%cthon`, because the
  no-Python test greps the binary for "python". Do not "fix" the spelling.

**Adding a feature.**
- Add one `Feature(...)` entry with `reach=1`, its issue, `since`, `kind`, a
  kwarg, `paths` and `solvers`: the solver families that honour it (each
  class's `FEATURE_SOLVER`, momwire#1980).
- A feature with a kwarg is resolved in its families' constructors by
  `_features.bind(self, self.FEATURE_SOLVER, name=value, ...)`, which refuses a
  constructor that skips one its family honours
  (`tests/test_feature_solvers_1980.py`). One with no kwarg is read with
  `enabled(name)` where it runs.
- Line 2 names a feature only where the running solver honours it
  (`stamp(solver=...)`, from the basis by `basis_solver`). An executable that
  carries a feature one of its bases ignores either refuses it there
  (`EXE_FEATURE_BASES`) or, where the variable is accepted, lists it in
  `EXE_IGNORED` so it is never stamped.
- Mark its tests `@pytest.mark.reach(1)`.
- `paths` lists only the feature's own test files. A PR that also edits a
  shared file such as `bspline.py` is therefore selected as stable path, with
  every path filter. That is conservative on purpose: the tripwire is what
  makes flags-in-shared-files safe.

**Merging.**
- Branch protection on `main` requires one check, `required`. It waits for the
  jobs it chose, polling every 3 min, with a 150-min deadline. A skipped job it
  chose counts as a failure.
- **Re-running a failed job does not re-run `required`.** It keeps its earlier
  verdict, so re-run it as well.
- `support/README.md` has the selection rules.

**The nightly** (`scripts/nightly/README.md`).
- Skylake runs it at 01:30 Pacific against `main`, and skips a night when
  `main` has not moved since the last green one.
- Every night: avx2 at one thread, exe == Python byte for byte, for all four
  exes, over the in-repo corpus (`scripts/nightly/corpus.txt`). Plus the fast
  perf sweep.
- Plus one rotating cell of {avx2, sse2} × {T1, T2, T4}. Its sse2 cells are
  what certify level 2, `ak-linux-sse2`, which has no PR job.
- Status goes to the pinned issue #1837.

**A red night.** The script proposes a severity, finds the first bad commit,
and does nothing else. **No agent reverts on its own:** propose, and Steve
decides.

| severity | what triggers it | response |
|---|---|---|
| severe | Z moves above 5e-12 relative, exe ≠ Python on a served deck, or a new sweep OUTCOME regression | revert within the day |
| moderate | smaller numeric drift, or a MEM or TIME flag | an issue, fixed before the next release |
| minor | anything else | an entry in `scripts/nightly/known.json` |

Each `known.json` entry names the issue that will retire it. Delete the entry
when that issue closes.

**Engine names** (Steve, 2026-11-21, momwire#2091):
- A SHORT name is the basis alone and carries no dash: `bs2` (the default
  degree-2 B-spline), `bs1`, `sg`, `razor2p`, `sinusoidal`, `pulse`,
  `hmatrix`, `arrayblock`.
- A LONG name is dialect, then basis: `nec5-bs2`, `nec42-bs2`,
  `nec5-razor2p`, `nec42-sinusoidal`, `nec2c-bs2`. The dialect parts are
  exactly `nec5`, `nec42`, `nec2c` (SimNEC identifies the dialect by those
  substrings in an engine's path).
- Never fold the dialect into a basis name: `bs42` and `sin42` are banned.
- `bspline`, `bspline-d1`, `sinusoidal-galerkin` and `razor-2p` are
  deprecated aliases (`_basis_names.BASIS_ALIASES`, plus pip-only console
  scripts), removed no earlier than two minor releases after 0.97.0; never
  write them in new text. `razor-nec5` is retired: refused by name.
- Solver FAMILY names (`bspline`, `razor`, `sinusoidal_galerkin` in
  `_features`), module and class names, and the CMake `MW_EXE_BASIS` build
  tokens are not basis names and keep their spelling.

## Dialects: what a deck means, and when to refuse

Steve, 2026-12-16. A deck read in a dialect (`nec2c`, `nec42`, `nec5`) is held
to that dialect's reference program, observed as a black box (never its source
or manual). Four rules, in order:

1. **Meaning follows the dialect.** Where the references read the same text
   differently, each dialect reads it as its own reference does. One reading
   is not right and the others wrong.
2. **Refuse at least as much as the reference.** Where the reference refuses,
   the dialect refuses too, by name. Where the reference answers, accept the
   deck only when our answer can be trusted; refusing where the reference
   answers is allowed.
3. **Never copy a wrong answer.** Where the reference's own answer is wrong
   (NaN, a silent short, a number with no defined meaning), refuse by name in
   every dialect. Do not reproduce it for fidelity.
4. **Guarding against user mistakes belongs in antennaknobs.** A deck that is
   legal and well defined but probably not what the user meant is still served
   here. antennaknobs refuses or warns, and can offer an override.

Precedents (2026-12-15):
- **Wires crossing mid-segment, with no junction.**
  - NEC-4.2 refuses the deck, so the `nec42` dialect refuses (rule 2).
  - NEC-5 solves it as an unjoined crossing, so razor2p solves it and matches
    NEC-5 (rules 1 and 2).
  - nec2c solves it with no warning.
  - The unjoined reading is legitimate: it is the limit of an insulated
    crossing. So antennaknobs refuses by default, and a design can declare the
    crossing intended (AK#2427, rule 4).
- **An all-zero parallel `LD 1`.**
  - nec2c, NEC-4.2 and NEC-5 all print NaN.
  - momwire used to drop the card and silently answer a short.
  - Every dialect now refuses it by name (rule 3).

## Lanes: run CI's commands, not your own

`Makefile` mirrors `.github/workflows/ci.yml` lane for lane — `make lint`,
`make test`, `make pynec`, `make integration`, `make slow`, `make crossgate`,
`make memgate`, and `make gates` for all of them. `tests/test_makefile_lanes.py`
asserts the two cannot drift apart, so prefer `make <lane>` over hand-rolling a
pytest invocation.

That tripwire gates the lane **commands**. It does not read version strings in
comments or `echo` lines, which is how the `lint` guard came to advertise a
ruff version CI had already moved off (fixed in momwire#720).
### The five certification lanes do not run on a PR — and you can ask for them

`test-macos`, `test-integration`, `test-slow`, `test-crossgate` and
`test-memgate` all carry the same condition:

```
(github.event_name == 'workflow_dispatch'
 || (github.event_name == 'push' && github.ref == 'refs/heads/main'))
&& needs.changes.outputs.code == 'true'
```

Two consequences, and the second is the one that gets missed:

- A PR touching C++ is merged on the evidence of `test` and `test-pynec`
  alone. The certification verdict arrives *after* it lands, which is where a
  surprise would surface — so confirm a fresh run started on main.
- **`workflow_dispatch` is in that condition on purpose**, so a branch can buy
  the verdict before merging: `gh workflow run ci.yml -R stevenmburns/momwire
  --ref <branch>`. `ci.yml` says so itself, at `test-macos` — "the same
  pre-merge pattern `eznec-dropin.yml` already provides for the Windows lane".
  A C++ change that would be expensive to revert should ask rather than
  assume.

The `changes.code` half also means a docs-only push to main skips all five,
so their absence from a run is not evidence they passed.

### `nightly`: whole-band sweeps that a stored-node unit test replaced

`.github/workflows/nightly.yml` runs `pytest -m nightly` (`make nightly`) once
a day when main moved, on every `v*` tag, and on dispatch. It holds the
grazing-band "interpolates to the bar" sweeps (momwire#1359), whose per-push
gate is `tests/test_grazing_interp_units_1359.py` reading stored nodes from
`tests/fixtures/grazing_1359/`. When that file's `test_the_fixture_is_current`
fails, the grid code the numbers depend on changed: run
`python tests/fixtures/grazing_1359/regenerate.py` (about a minute), read the
"moved vs the previous fixture" line it prints, and commit the `.npz` files.
A `nightly` test is also `slow`, so no other lane runs it, and nothing waits
on it before a merge -- dispatch it on a branch that changes the grid.

## Test duration and performance: what CI timing can and cannot tell you

**CI wall time never gates.** GitHub's runners spread ~3x on the same code:
on windows-2025 the v0.70.0 tag's own run timed two enrichment tests at
5.1-6.7 s, a re-run of that tag on 2026-10-03 at 7.5-12.5 s, and main's
full-matrix run at up to 19.3 s. A gate whose threshold sits inside its
instrument's spread fails on noise, so the old 20 s hard ceiling in
`tests/time_budget.py` now REPORTS like the 5 s one (opt-in fail for a quiet
local box: `MOMWIRE_ENFORCE_TIME_BUDGET=hard` or `=1`; CI never sets it).

Two concerns, two instruments:

- **Test-cost hygiene** (keep the default lane fast). A long test may land.
  Every CI pytest step uploads per-test call durations as a `durations-*`
  artifact (Linux/macOS from `ci.yml`, Windows/macOS from `wheels.yml`'s
  cibuildwheel test). At release prep, `scripts/test_durations.py` takes the
  **median** over the last ~25 green main runs per job/OS and flags
  default-lane tests over the 5 s budget; those move to `slow` in their own PR
  before the tag (release skill, precondition 4).
- **Speed regressions** are judged only by paired, interleaved, same-machine
  base-vs-change runs on a quiet box (Skylake; the Windows box for Windows)
  and by the pre-tag sweep. Never by a CI job's duration, and never by one
  test's time in one run.

Dispatching `wheels.yml` on a branch buys **correctness** on Windows (MSVC,
the real wheel), not timing evidence.

PR #1307 (two enrichment tests marked `slow` for Windows variance against the
old 20 s gate) was opened before this rule. Its marks stand — the tests are
legitimately slow on Windows — unless the median data says otherwise.

## A gate can be green and measure nothing

Worse than a red gate, and this repo has produced the shape twice.

`scratch/1029-block-circulant/s_ab_gates.py`'s `fill()` builds its **own**
`BuriedFills` rather than going through
`BSplineSolver._compute_Z_operator_buried`. Anything wired into the solver
therefore never reaches the A/B built on it: momwire#1115 part 3's `out=`
lever was invisible to `p2_default_path.py`, which ran the transient path on
BOTH sides and reported Z bit-identical. The tell was that a lever whose whole
premise is reassociation cannot be bit-identical — instrumenting the four call
sites gave `{'out': 0, 'transient': 4}`, and with the harness carrying the
flag, `{'out': 4, 'transient': 0}` and real numbers (1.85e-13 and 2.31e-13
against a 1e-12 gate).

So: when a scratch harness is the gate, check which branch actually ran before
believing an agreement number. A harness that constructs the object under test
is not exercising the seam that constructs it in production.

The same applies to a phase's memory attribution. `p2_memory_probe.py` reports
`added_at_peak_mb`, which is tracemalloc's peak *inside* a call — a large
allocation there is not the same thing as a contribution to the process peak,
and momwire#1126 exists because the two were read as one.

### A narrowed refusal: test everything the old one caught

When a refusal is narrowed to serve a case, the cases it used to catch by
accident start being solved too, and its old gates say nothing about them.
momwire#1138 (09-19, first in v0.65.0) narrowed the crossing-junction refusal
so that an above-side junction next to a crossing would be served. Its argument
(a junction's by-parts end terms cancel through its own KCL row) holds for a
plain junction, and its gate measured exactly that. The old refusal had also
been catching junction PORTS, where the boundary term is the impressed voltage
and nothing cancels. No gate of #1138 had a port, so end drive beside any
interface-crossing wire went from refused to silently wrong (−j357,000 Ω for
about −j20 Ω) for two months, until #1487 / #1934.

So, before narrowing a refusal, list every kind of input the old predicate
caught: port kinds (gap, segment, junction port, node gap), ground kinds,
which side of the interface, wire shapes. Give each kind that becomes served a
gate against an independent answer, such as a gap feed on the same structure,
another basis, or NEC-5. The kinds that are not meant to become served should
still refuse by name.

## Linting: the contract

CI runs **two** gates: `ruff check` **and** `ruff format --check`. A green
`check` does not mean the lint job passes.

**`select` is pinned explicitly** in `[tool.ruff.lint]` (momwire#720). Ruff's
implicit default is not a constant — between 0.15.21 and 0.16.5 it grew from
59 enabled rules to 414, which is why an unpinned bump used to turn CI red on
unchanged code. With `select` written down, a bump changes how a rule
*behaves* but never *which* rules run.

So bumping ruff is now cheap: the pin in `ci.yml`, plus the version the
Makefile's `lint` guard advertises. It is **not** the repo-wide cleanup the
old comments implied.

**Formatting is not governed by `select`.** Re-run `ruff format` after a bump
and take the diff — 0.16 added Markdown to the formatter's scope, so a bump
reformats `.md` files no earlier ruff touched (324 files at 0.16.5 here vs
267 at 0.15.21).

The rule set here is smaller than antennaknobs': `extend-select = ["B023"]`
only, per-file-ignored under `scripts/` and `site/figures/`. antennaknobs also
carries `BLE001`, `TID252` and `S310`; do not assume a directive style that
works there passes here, or vice versa.

### `unfixable = ["F401", "RUF100"]` — leave both in

**RUF100's fix deletes the whole comment, prose included**, so
`# noqa: B023 — consumed in this iteration` loses its justification along
with its suppression. Worse, it reads a directive as dead whenever the rule
it names is not *currently* selected — so a `--fix` run taken while auditing
which rules to adopt deletes exactly the annotations that are the argument
for adopting them.

Not hypothetical: **22** directives in this tree are reported unused today
(they name rules this repo has not selected). Before RUF100 was listed here
they were all marked `[*] fixable`, i.e. one `--fix` from gone.

When auditing directives, measure with **`--extend-select RUF100`**, never
`--select RUF100` — the latter *replaces* the rule set, so every directive
naming a now-unselected rule reads as unused.

### `# noqa: E402` on the `sys.path` idiom — dead only in the INLINED form

Ruff's E402 exempts an import only when *every* statement above it is itself
exempt: imports, the docstring, comments, dunder assignments, and `sys.path`
mutations. The mutation does **not** confer the exemption on what follows — it
is simply one more exempt statement. One ordinary assignment anywhere above the
import ends it, and its position relative to the mutation is irrelevant.
Measured 2026-09-01, identical under `ruff@0.15.21` and `ruff@0.16.5`:

| shape | E402 |
|---|---|
| `sys.path.insert(0, str(Path(__file__)...))` then the import | exempt |
| `HERE = Path(__file__).resolve().parent` **before** the mutation | **fires** |
| the same assignment **after** the mutation, above the import | **fires** |
| `__version__ = "1"` (dunder), then the mutation | exempt |
| `sys.path.append(...)` | exempt |
| ordinary `X = 1` then the import | fires (the case the rule is for) |

So only the fully inlined head-of-file shape needs no directive:

```python
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

from momwire import BSplineSolver  # exempt — no E402, no noqa needed
```

**The two repos sit on opposite sides of that line, so an audit does not
transfer.** antennaknobs has 320 directives and *zero* dead, because its probes
bind `HERE = Path(__file__).resolve().parent` first and that ends the exemption.
Here the scripts inline the expression, so the directive really is a no-op — but
only in those files. See antennaknobs' CLAUDE.md for that side of it.

**Do not sweep `noqa: E402` by pattern.** Most are load-bearing: of the 35 lines
carrying one (measured 2026-09-01), only 14 are dead, and the two sets do not
overlap at all — deleting the other 21 turns the gate red. Those 21 are live for
a third reason again: they are deep mid-file imports
(`tests/test_extended_kernel_bspline.py:657`,
`tests/test_sinusoidal_galerkin.py:1241`) sitting after hundreds of lines of
ordinary code, which is precisely what E402 exists to flag.

**Any inventory of dead directives goes stale faster than it gets cleaned.**
momwire#761 was filed against 22 (16 removable, 6 `non-enabled` keepers). While
*this* note sat in review, #760/#762/#769 landed and took the tree to **24/17/7**
— `tests/test_sign_timestamp_755.py:36` is a 14th dead E402 and
`scripts/probe_quadrature_defaults.py:327` a 7th keeper. Hours, not weeks. Read
the issue's file:line lists as of-a-date and re-measure before acting on one.

A dead directive is not always this idiom, either. `tests/test_harrington.py`
has no `sys.path` call anywhere; its import is preceded only by a docstring and
comments, so nothing triggers E402 there in the first place. Decide each site
from the lines *above* the import, not from the directive on it.

The **file-level** form is legitimate where it is earned:
`validation/momwire_backend.py:99` carries `# ruff: noqa: E402` for six imports
that must follow env-var setup, and RUF100 correctly never reports it.

## Building the C++ extension

`make build`. setuptools has no per-object staleness check — it recompiles
*every* source in an extension when one is newer, which after the
`_accelerators.cpp` split (momwire#687) is five compiles per edit. `make build`
wires `ccache` through `BUILD_ENV`, which is what makes the split pay: a real
edit is ~12-28 s instead of ~48 s.

After moving the submodule pointer, assume the built extension is stale and
rebuild before trusting any local solve.

## AVX-512 is off at every entry point — measure with it off

numpy's ufuncs (exp, log, the inverse trig and hyperbolics, cbrt, ...) and
OpenBLAS's SkylakeX kernels round differently under AVX-512. On Rocketlake
they moved 21 of the 108 golden printouts (every one a network deck, BLAS the
bulk of it). So `momwire_serve_client.pin_cpu_env` sets
`OPENBLAS_CORETYPE=Haswell` on an AVX-512 CPU (nothing on any other), plus
`NPY_DISABLE_CPU_FEATURES` naming only the AVX-512 targets the installed numpy
dispatches on that platform (`numpy_avx512_features`; for numpy 2.4 on: X86_V4 AVX512_ICL
AVX512_SPR on Linux, X86_V4 AVX512_ICL on macOS, none on Windows, whose
wheels dispatch none; numpy 2.6 warns on a name it does not dispatch,
gh-33027) in the thin clients, the plain `momwire-nec2c*`
console scripts (their entry is `momwire_serve_client.stock_main`, which pins
and then runs the portal: an entry that imports `momwire` first has already
read numpy in), `python -m momwire...` (the package's first lines pin when
the module run is momwire's own, momwire#1536), the frozen `entry.py`, the
pool's worker env, the standalone exe's embedded Python, and the gates:
`tests/conftest.py`, `scripts/golden_printouts.py`, `scripts/eznec_freeze/smoke.py`
and `scripts/core_split/printout_compare.py` (so `exe_compare`/`stream_compare`); `standalone/build_openblas.sh` leaves SKYLAKEX out of
`DYNAMIC_LIST`. With all of that, Rocketlake moves 1 of 108 (the
`synthetic_ld5_virtual` bspline cancellation crumb).

The pin state is part of every resident server's key
(`cpu_pin_identity`, momwire#1536): a server keeps the kernels it loaded, so a
call under a different pin, or a user's opt-out, gets a server of its own.

GitHub's runners are NOT all free of AVX-512: the Windows runner and some
Linux ones have it (both found on PR #1533's dispatches). A gate that compares
a pinned entry point against an in-process reference has to pin its own
process too, or it fails on those runners only.

The trap: a scratch script that imports numpy itself is NOT pinned, so a
Rocketlake measurement taken with one moves against a Haswell or Skylake one
for a reason that is not the change under test. Put
`import momwire_serve_client; momwire_serve_client.pin_cpu_env()` above the
numpy import, or export the two variables. A plain `import momwire` does not
pin.

## Quadrature: `n_qp_pair` is not a converged default

`n_qp_pair=4` entered in the first bspline commit ("straight-wire first cut")
and has never been re-derived. It under-integrates *cross-edge* pairs, which
makes results depend on how a *straight* wire was subdivided. See momwire#743
for measurements. (It is near-exact, not exact, for same-edge pairs — see the
accuracy note below.)

**There are two knobs and only one of them still has a ceiling.** Getting that
backwards is how the workaround this section used to document outlived the
refusal it was for.

| knob | pairs | ceiling | over it |
|---|---|---|---|
| `n_qp_pair` | cross-edge | **none** — `BSPLINE_MAX_N_QP` is literally `static_cast<size_t>(-1)`, so the C++ guard is always true (momwire#762 tiled the six off-edge kernels) | runs *accelerated*, silent |
| `n_qp_pair_same_edge` | same-edge reg kernel, which #762 did **not** tile | `SAME_EDGE_MAX_N_QP` = **8** | `serves_n_qp()` **routes to numpy** with a `RuntimeWarning` naming the ceiling — correct, slower, cost grows as n_qp² |

So **nothing refuses any more, on either knob.** The old `sys.meta_path`
extension-blocker documented here was a workaround for a `RuntimeError: n_qp
too large`, and momwire#769 replaced that raise with the fallback above. Its
tests are `tests/test_accel_fallback.py`. Re-measured on `origin/main` @
`9eda56f`, the accelerator loaded, on that file's own 12-segment decks — every
order from 4 to 32 solves on both knobs and both decks:

```
n_qp_pair            straight: 4..32  all Z = 70.19390 -18.58923j  (silent)
                     bent:        4       Z = 31.33852-134.21518j
                                  8..32   Z = 31.33854-134.21523j

n_qp_pair_same_edge  straight:    8       Z = 70.19398 -18.58811j  accelerated
                                  9       Z = 70.19399 -18.58802j  numpy, warns
                                 32       Z = 70.19401 -18.58771j  numpy, warns
```

**The same-edge drift above is not accuracy to be bought.** That knob is the
*memory* cost — one edge's `(N_e*n_qp, N_e*n_qp)` R table, quadratic in both —
and it buys nothing: every pair on an unsplit edge is same-edge, so the answer
must not depend on it. It moves in the 6th digit here only because the same-edge
*smooth-kernel* piece does read it, which on a coarse mesh shows; it is
bit-identical by N=400. `test_n_qp_pair_same_edge_is_the_memory_knob_and_moves_nothing`
holds that at a 1e-2 span. Raise the **cross-edge** knob for accuracy.

**Since momwire#906 the cross-edge order is a LADDER, not one number.** A
pair's order follows its centre distance over the longer segment: buried decks
resolve `pair_order_ladder` to `((2, 8), (16, 4))` under the base 32, so the
32 is paid only by pairs under two lengths apart (~1 % of a radial screen) and
87 % of the pairs run at 4, at the same Z to the printed digit. Free space
resolves to no ladder until momwire#907 measures the flip, so every real-k
fill is still the pre-#906 kernel bit for bit (`tests/test_pair_order_ladder_906.py`
G-906-2). Consequences: a buried timing at `n_qp_pair=32` is no longer the
4.8x #760 measured, and a per-pair accuracy claim about "the order" must say
which tier — the numpy twin carries the same selection, so it remains a sound
oracle for the C++ path. (Those are #906's numbers. Today, after momwire#1752,
#2366 and #2367, a buried deck's ladder is `((4, 4),)`, and since momwire#2374
its base order is `DEFAULT_N_QP_PAIR` = 8, the one order every deck resolves
to; there is no separate buried constant.)

**Measure the cross-edge knob on a BENT deck.** Since momwire#759 a straight
wire has one edge and never enters the off-edge kernel at all, so `n_qp_pair`
moves nothing there and a straight-wire sweep converges *vacuously* — the
identical straight column above is that artefact, not evidence. The bent deck
is where this section's first paragraph is visible: q=4 differs from the
converged value in the 7th digit.

To take the pure-Python path deliberately, do what `test_accel_fallback.py`
does — monkeypatch the `_HAVE_*_ACCEL` flags in `momwire._bspline_kernels` —
or just ask for a same-edge order above 8. The two paths agree to ~1e-9 at the
ceiling, so numpy is a sound oracle. On a deck this small the fallback is cheap
(single-shot: 0.005 s at q=8, 0.020 s at q=32), so **do not quote those
figures as the cost** — the cliff `serves_n_qp` warns about needs a deck big
enough for the same-edge fill to matter.
