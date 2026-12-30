# Hierarchical (H-matrix / ACA) MoM accelerator — `HMatrixSolver`

`momwire.hmatrix.HMatrixSolver` is a distance-based accelerator for the B-spline
Galerkin MoM. It is a subclass of `BSplineSolver` and reuses that solver's
geometry build, basis-polynomial extraction, kernels, source vectors, and KCL
machinery verbatim. The only thing it replaces is the **dense O(N²)
impedance-matrix assembly + dense LU solve**, with:

- a **block-cluster partition** of Z into *near* (dense) and *far*
  (well-separated, compressible) blocks, and
- **Adaptive Cross Approximation (ACA)** low-rank factors for the far blocks,
- solved iteratively with **GMRES** driven by a fast **H-matvec** and a
  **near-field sparse-LU preconditioner**.

The idea is the standard one from the BEM/MoM literature: the interaction
kernel `G = exp(-jkR)/(4πR)` is smooth once two basis-function supports are
well separated, so the corresponding Z block is numerically low rank and ACA
captures it from `O(r·(m+n))` sampled entries instead of the full `m·n`.

## Status: numpy/scipy prototype (phased plan)

This is a **functional, validated prototype**. The goal of this phase was to
prove the algorithm — accuracy, compression, and operation-count scaling —
in pure numpy/scipy, deferring the constant-factor C++ work. Where it stands:

| Phase | What | State |
|-------|------|-------|
| 0 | On-demand Z block evaluator `zblock(I, J)` | ✅ exact to ~1e-16 vs dense |
| 1 | Cluster tree + admissible/near block partition | ✅ exact cover |
| 2 | ACA far blocks + `HMatrix` container + H-matvec | ✅ |
| 3 | GMRES solve + near-field preconditioner + KCL | ✅ matches dense ~1e-6 |
| 4 | Scaling study + engine/web integration | ✅ |
| 5a | Algorithmic: same-edge fill restricted to near band O(N·leaf) | ✅ |
| 5b | C++ fused off-edge block assembler for the ACA fill | ✅ |
| 5c | C++ H-matvec / stronger preconditioner | ⏳ future (H-matvec not a bottleneck) |

## How it works

1. **Cluster tree** (`_aca.build_cluster_tree`): a binary space partition over
   each basis function's support bounding box, bisecting the longest axis at
   the median until clusters hold `aca_leaf_size` (default 32) bases.
2. **Block-cluster partition** (`_aca.build_block_tree`): recursively pair
   clusters; emit a *far* block when admissible
   `min(diam(s), diam(t)) ≤ aca_eta · dist(s, t)` (default `aca_eta=1.0`),
   recurse otherwise, emit a *near* block when two leaves are still
   inadmissible. The far + near leaves tile the n×n index product exactly.
3. **Assembly** (`build_hmatrix`): near blocks are built densely with
   `zblock` (including the analytic same-edge / near-singular path); far
   blocks are compressed with `aca_partial`, sampling the **off-edge kernel
   only** (a far block is well separated by construction, so even two
   segments on the same long wire are far enough apart that the
   `a²`-regularised GL kernel is accurate — no same-edge analytic block is
   ever built). A far block that fails to compress falls back to dense.
4. **Solve** (`_solve_hmatrix`): the dense near blocks form a sparse
   near-field matrix; augmented with the KCL junction rows into the saddle
   system `[Z Aᵀ; A 0]` and factorised once with `splu` — used both as the
   GMRES preconditioner and the initial guess. Z is applied via the
   H-matvec. Free-space, no-enrichment only; ground-plane and
   singular-enrichment cases fall back to the dense `BSplineSolver` path.

## Validation

Against the dense `BSplineSolver` at matched mesh:

- `zblock` (exact `same_edge=True` mode) reproduces arbitrary sub-blocks of
  the dense Z to ~1e-16.
- end-to-end `MomwireEngine(...).impedance()` (antennaknobs) matches the dense bspline engine
  to **~1.1e-4 (rhombic)** and **~2.1e-5 (all 8 bowtiearray2x4 feeds)** at
  `aca_tol=1e-5` — far below the ~1% engine-to-engine variation (1.1e-4 on
  rhombic's 680 Ω is 0.07 Ω). The far-block off-edge GL kernel deviates from
  the dense same-edge analytic moments by ~1e-5 on intra-wire far pairs;
  tightening `aca_tol` and keeping `same_edge=True` recovers ~1e-7 agreement
  at higher fill cost.

> **`aca_tol` IS NOT THE ERROR IN Z** (momwire#971). It bounds the rank
> truncation of ONE admissible block; the error in the driving-point impedance
> is the accumulation over all of them, and measured it runs **10² to 10³
> times** `aca_tol`, erratically. The default was 1e-4 and left up to **7.4 %**
> on repeated-element decks — the two numbers above are what a *favourable*
> deck gives, not a bound. It is 1e-6 now, which held every ladder cell inside
> 1.2e-4.
>
> It is also **not monotone in the mesh**, which is what made it look like a
> divergence. `arrays.folded_invveearray` against dense degree 2 at
> `aca_tol=1e-4`, relative:
>
> | nominal_nsegs | 21 | 31 | 42 | 52 | 63 | 84 |
> |---|--|--|--|--|--|--|
> | hmatrix | 8.4e-3 | 8.0e-3 | **3.7e-2** | **3.9e-2** | 5.7e-3 | 6.0e-3 |
> | arrayblock | 1.5e-2 | 9.9e-3 | **7.4e-2** | 5.0e-2 | 5.8e-3 | 1.0e-2 |
>
> It spikes at 42–52 and comes back down; a two-rung ladder sampling 21 and 42
> reads that as growth with refinement, and it is not. At `aca_tol=1e-8` all
> six rungs are 1e-7…4e-6, flat — the ACA converges.
>
> `aca_eta` is not the knob for this even though it looks like it on one rung:
> 1.0 → 0.7 took n=42 from 3.7e-2 to 1.75e-4 and made n=21 slightly *worse*.

## Scaling (`scripts/hmatrix_scaling.py`)

Fixed-length wire, mesh refined, `aca_tol=1e-5`, `aca_eta=2.0`, degree 1:

> **This is one geometry: a single straight wire in free space** (momwire#977).
> Compression has its best case here, with 66–98 % of the matrix far. Antenna
> decks are less favourable. The 2026-09-09 crossover ladder covered 206 cells
> on catalog classes (a rhombic, an LPDA, a compact loop, a many-wire whip), both
> grounds and degrees 1 and 2 (antennaknobs
> `docs/status/2026-09-09-hmatrix-crossover-ladder.md`).
>
> - **Wins:** the H-matrix beat dense in **3 of 101** comparable cells, all
>   `wire.rhombic` at ~8,000 bases on finite ground (0.78–0.98×).
> - **The LPDA** was still 1.58× slower at 4,896 bases.
> - **The ground-coupled compact loop** got slower as its mesh was refined,
>   reaching 16.4×.
>
> So read "N ≥ ~500" and "~12×" below as the straight-wire case only. The route
> stays opt-in (#973).

```
   N   far%  rank  store%    relZ    Dfill(C)  Hbuild   Dsolve  Hsolve  iters
  250   66%  ~5    49.4%   1.5e-07    0.11s     0.14s    0.027s  0.05s     3
  500   82%  ~5    30.9%   3.6e-07    0.43s     0.28s    0.059s  0.13s     4
 1000   91%  ~5    18.9%   4.9e-07    1.54s     0.53s    0.114s  0.35s     5
 2000   95%  ~5    11.1%   3.6e-06    6.16s     1.05s    0.327s  0.76s     6
 4000   98%  ~5     6.4%   2.6e-06   25.01s     2.31s    1.825s  1.76s    13
```

(`Hbuild` uses the C++ fused off-edge assembler; `Hsolve` is a full solve
including its own build, which reuses the warm same-edge / context caches.)

What this shows:

- **Storage is the headline win.** It halves on every mesh doubling
  (49% → 6.4% of dense) at **constant far-block rank ~5** — the O(N log N)
  H-matrix behaviour. Same trend on a 0.5λ dipole and a 4λ wire: the
  admissible blocks are sub-wavelength so there is no oscillatory rank
  growth in this size range.
- **Accuracy is flat at ~1e-6** across all N — compression hides no error.
- **The H-build beats the C-accelerated dense fill** for N ≥ ~500 — at N=4000,
  2.2 s vs 25 s, an **11× win that widens with N** (`Hbuild` ~O(N log N),
  `Dfill` ~O(N²)). Two changes got here: (1) an algorithmic fix computing
  same-edge near-field moments only over each near block's contiguous
  sub-range (~2·leaf) instead of the full O(N_edge²) edge block (had been
  ~68% of build time); (2) a C++ fused off-edge block assembler
  (`_accelerators.bspline_assemble_offedge_block`) that quadratures the
  moments and does the Galerkin combine in one pass for the ACA row/column
  sampling, replacing the per-row numpy orchestration + einsum (~2.6×).
- **End-to-end the H-matrix now beats the dense path ~12×** at N=4000
  (~2 s vs ~26 s) and the gap widens. The GMRES iteration count stays low
  (3 → 13 over N=250 → 4000) thanks to the first-ring preconditioner below;
  the solve is not the bottleneck at these sizes.

### Known limitations / next work

- **C++ ACA fill — done.** `_accelerators.bspline_assemble_offedge_block`
  fuses the off-edge moment quadrature and the Galerkin combine for the ACA
  row/column sampling (used by `HMatrixSolver._offedge_block_evaluators`,
  gated by `hmatrix_use_accel`). Falls back to the pure-numpy `zblock` path
  when the extension is absent or `degree > 2`.
- **Remaining C++ targets:** the per-block ACA pivoting loop itself
  (`aca_partial`) and the near-block dense fill still run in Python; the
  H-matvec is already negligible so it is intentionally not a target.
- **Preconditioner (first-ring near-field).** GMRES iteration count grows
  with N as the near-field captures a shrinking fraction of the operator. The
  preconditioner therefore uses a *stronger* near-field than the operator:
  every leaf-scale far block that is inadmissible at `precond_eta`
  (default 0.5·`aca_eta`) — the thin "first ring" just outside the near band —
  is folded into the sparse preconditioner as a dense reconstruction of its
  already-computed low-rank factors (no extra kernel work; the operator stays
  compressed). This cuts iterations ~40% (e.g. 22 → 14 at N=4000). Net effect:
  **~1.3–1.4× faster for multi-RHS solves** (Y-matrix ports, frequency sweeps)
  where the one-time `splu` factorisation is amortised across columns;
  roughly neutral (slightly slower) for a single RHS, where it isn't. Set
  `precond_eta = aca_eta` to disable.

  What did *not* work, and why (documented so it isn't re-attempted): a
  spectral **coarse-space deflation** of the smooth modes. The near-field
  preconditioned operator has only a handful of eigenvalues spread from 1, and
  those eigenvectors are smooth and perfectly captured by a contiguous coarse
  space — yet deflating them (verified with *exact* arithmetic on the dense
  problem) does not reduce GMRES iterations at all. The MoM EFIE matrix is
  complex-symmetric and **non-normal**, so its convergence is not governed by
  the eigenvalue spectrum; a denser near-field helps, eigenvalue deflation
  does not.

- **Scalable solve (future).** At present sizes the solve is not a wall-clock
  bottleneck (~0.3 s vs ~2 s build at N=4000). For *much* larger N the
  `splu` of the near-field preconditioner itself becomes the limit; an H-LU
  factorisation or a sparse approximate inverse (applied without a full
  sparse LU) would be the scalable replacement — not a stronger near-field,
  which only shifts cost from iterations to factorisation.
- **Electrically very large structures:** when admissible blocks exceed ~λ
  the Helmholtz kernel becomes oscillatory and standard ACA rank grows;
  directional/butterfly/HF-FMM techniques would be needed. Not hit by the
  current antenna examples.
- **Ground plane + singular enrichment** in the hierarchical path (currently
  dense fallback).

## Usage

```python
from momwire import HMatrixSolver
from antennaknobs.engines import MomwireEngine

# directly
sim = HMatrixSolver(wires=[...], degree=1, aca_tol=1e-5, aca_eta=2.0)
z, coeffs = sim.compute_impedance()

# via the engine (selectable like any other momwire solver)
eng = MomwireEngine(
    builder, solver=HMatrixSolver, solver_kwargs={"degree": 1, "aca_tol": 1e-5}
)
z = eng.impedance()
```

Web UI / server: registered under the `hmatrix` model key.

> **The route steps aside when the tree FRAGMENTS** (momwire#972). A structure
> split into thousands of separate wires makes a cluster tree of tens of
> thousands of small blocks, and ACA then fetches one row or column per block
> through the off-edge kernel — measured 55 % of the time on
> `verticals.elt_whip` (4,067 wires, 12,405 bases, 18,354 far blocks), which
> exceeded 600 s against 83 s dense. Above `_FRAG_FAR_PER_BASIS` far blocks
> per basis, and with at least `_FRAG_MIN_FAR_BLOCKS` of them, the solve takes
> the dense route and says so through an `HMatrixFragmented` advisory. It only
> switches if the dense matrix fits `_FRAG_DENSE_MAX_GB` — a fragmented deck
> is exactly the shape that can be too big for the fallback, and trading a
> slow answer for an out-of-memory one is not a fix.

> **`ArrayBlockSolver` judges its OWN operator** (momwire#2486). It builds the
> cluster tree only when its element partition is degenerate, so only then
> does the tree's test decide. A lattice the FFT path serves never takes the
> dense route; the per-pair operator does when its P(P-1) coupling blocks
> cross the same two thresholds, with an `ArrayBlockFragmented` advisory (a
> subclass of `HMatrixFragmented`). Inherited whole, the tree's test had sent
> an invented 20x20 dipole grid (16,400 bases) dense in 45.8 s where the
> lattice answered in 6.5 s, 2.7e-10 apart. Every dense fallback on either
> class now reads `"dense"` in `fill_report()["route"]`, and
> `ArrayBlockSolver.solver_diag()` names it, with the reason.

> **The route says when it cannot resolve R** (momwire#1101). Its compression
> and solve errors are relative to the structure, so they land on Z_in as an
> absolute floor: invisible on a 50 ohm antenna, larger than R itself on a
> small, heavily reactive loop (R of milliohms beside |X| of a kilohm). After
> a single-source solve, `HMatrixSolver.resistance_floor` estimates that
> floor from the solve already paid for (the GMRES residual projected on the
> served currents, plus each far block's last ACA term projected the same
> way). When the floor is at least |R| an `HMatrixUnresolvedResistance`
> advisory fires, and the dense route answers instead if its matrix fits
> `_FRAG_DENSE_MAX_GB`, the fragmentation fallback's budget above (Steve,
> 2026-12-19); the advisory then says the answer is `BSplineSolver`'s. Over
> the budget the H-matrix answer is served, with the advisory naming the
> dense matrix's size. `r_dense_fallback=False`, or
> `MOMWIRE_HMATRIX_R_DENSE_FALLBACK=0` for the drop-ins, keeps the H-matrix
> answer and the advisory's first sentence: use the dense `bs2` basis, or
> tighten `aca_tol` and `solve_tol` together. Dense rather than tightened,
> because #1101 measured the decks that fire to be electrically small, where
> the tolerances that resolve R cost 3.6x dense. The derivation and the
> measurements are the comment above the class in `hmatrix.py`.

Knobs: `aca_eta` (admissibility looseness), `aca_leaf_size` (cluster leaf
size), `aca_tol` (per-block ACA truncation tolerance, default **1e-6** since
momwire#971 — see the warning below; it is NOT the error in Z), `solve_tol`
(GMRES tolerance),
`swept_dense_max_bases` (basis-count ceiling below which frequency sweeps
take the batched dense route instead of rebuilding the operator per k —
issue #262; 0 disables the dispatch, `None` takes the class default),
plus all the inherited `BSplineSolver` parameters (`degree`, `n_qp_pair`, …).
