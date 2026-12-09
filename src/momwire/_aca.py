"""Kernel-agnostic hierarchical-matrix primitives: cluster tree, block
cluster tree (admissible/inadmissible partition), and (later) ACA.

Geometry only here — nothing about the MoM kernel. `HMatrixSolver` feeds in
per-basis axis-aligned bounding boxes (the extent of each basis function's
wire support) and gets back a partition of the index product [n]x[n] into
*admissible* (far, low-rank-able) and *inadmissible* (near, dense) leaf
blocks. The admissibility test is the standard

    min(diam(s), diam(t)) <= eta * dist(s, t)

with diam the bounding-box diagonal and dist the gap between boxes (0 when
they touch/overlap). Smaller eta => stricter => fewer/larger near blocks.
"""

import numpy as np

from ._cancel import _Cancelable
from ._vec3 import norm3


class Cluster:
    """A node of the binary space-partition cluster tree.

    `indices` are the basis indices contained in this cluster; `lo`/`hi` the
    axis-aligned bounding box (over the basis support boxes) of those indices.
    """

    __slots__ = ("indices", "lo", "hi", "left", "right")

    def __init__(self, indices, lo, hi, left=None, right=None):
        self.indices = indices
        self.lo = lo
        self.hi = hi
        self.left = left
        self.right = right

    @property
    def is_leaf(self):
        return self.left is None

    @property
    def size(self):
        return len(self.indices)

    @property
    def diam(self):
        return float(norm3(self.hi - self.lo))

    def leaves(self):
        if self.is_leaf:
            yield self
        else:
            yield from self.left.leaves()
            yield from self.right.leaves()

    def n_nodes(self):
        if self.is_leaf:
            return 1
        return 1 + self.left.n_nodes() + self.right.n_nodes()


def build_cluster_tree(indices, box_lo, box_hi, leaf_size=32):
    """Recursively bisect `indices` along the longest box axis at the median
    of the per-basis box centers. `box_lo`/`box_hi` are global (N, 3) arrays
    indexed by basis id. Stops when a node holds <= `leaf_size` indices.
    """
    idx = np.asarray(indices, dtype=np.int64)
    lo = box_lo[idx].min(axis=0)
    hi = box_hi[idx].max(axis=0)
    node = Cluster(idx, lo, hi)
    if idx.size <= leaf_size:
        return node

    centers = 0.5 * (box_lo[idx] + box_hi[idx])
    axis = int(np.argmax(hi - lo))
    split = float(np.median(centers[:, axis]))
    left_mask = centers[:, axis] <= split
    # Degenerate median (many coincident centers): fall back to an
    # index-count bisection on the sorted axis so the recursion terminates.
    if left_mask.all() or not left_mask.any():
        order = np.argsort(centers[:, axis], kind="stable")
        left_mask = np.zeros(idx.size, dtype=bool)
        left_mask[order[: idx.size // 2]] = True

    node.left = build_cluster_tree(idx[left_mask], box_lo, box_hi, leaf_size)
    node.right = build_cluster_tree(idx[~left_mask], box_lo, box_hi, leaf_size)
    return node


def box_distance(a, b):
    """Euclidean gap between two axis-aligned boxes (0 if they overlap)."""
    delta = np.maximum(np.maximum(a.lo - b.hi, b.lo - a.hi), 0.0)
    return float(norm3(delta))


def admissible(a, b, eta):
    d = box_distance(a, b)
    if d == 0.0:
        return False
    return min(a.diam, b.diam) <= eta * d


def build_block_tree(s, t, eta, leaf_size_stop=None):
    """Partition the product s.indices x t.indices into far (admissible) and
    near (dense) leaf blocks. Returns (far_blocks, near_blocks), each a list
    of (Cluster s, Cluster t) pairs.

    Standard block-cluster recursion: emit a far block as soon as the pair is
    admissible; recurse otherwise, subdividing whichever cluster(s) are not
    leaves; emit a near block when both are leaves and still inadmissible.
    """
    far = []
    near = []
    stack = [(s, t)]
    while stack:
        cs, ct = stack.pop()
        if admissible(cs, ct, eta):
            far.append((cs, ct))
        elif cs.is_leaf and ct.is_leaf:
            near.append((cs, ct))
        elif cs.is_leaf:
            stack.append((cs, ct.left))
            stack.append((cs, ct.right))
        elif ct.is_leaf:
            stack.append((cs.left, ct))
            stack.append((cs.right, ct))
        else:
            stack.append((cs.left, ct.left))
            stack.append((cs.left, ct.right))
            stack.append((cs.right, ct.left))
            stack.append((cs.right, ct.right))
    return far, near


def aca_partial(get_row, get_col, m, n, tol=1e-3, max_rank=None, return_pivots=False):
    """Adaptive Cross Approximation with partial pivoting.

    Builds a low-rank factorisation A ~ U @ V (U: (m, r), V: (r, n)) of an
    (m, n) block sampling only ~r full rows and r full columns of A via the
    callables `get_row(i) -> (n,)` and `get_col(j) -> (m,)`. Stops when the
    newest rank-1 update's Frobenius norm drops below `tol` times the running
    Frobenius norm of the accumulated approximation.

    Returns (U, V), or (U, V, used_rows, used_cols) with `return_pivots`.
    Pure linear algebra — knows nothing about the kernel.

    THE STOPPING RULE CANNOT DETECT STAGNATION (#973). It tests the newest
    update against the accumulated norm, and partial pivoting can exhaust a
    subspace: the updates then go small because the pivots are trapped, not
    because the approximation is good. Measured on the skyloop_lmatch global
    Sommerfeld remainder, the true relative error froze at 0.782 while
    ||u||*||v|| fell six orders of magnitude, and at a tolerance two decades
    tighter it stayed frozen for FORTY further ranks before a pivot escaped
    and the error collapsed. In that regime the tested quantity is
    anti-correlated with progress, so no threshold on it — and no choice of
    `tol` — separates "converged" from "stuck". A caller that needs a
    trustworthy factorisation must check the result against the kernel from
    OUTSIDE this loop; `return_pivots` exists so it can sample entries this
    run never looked at.
    """
    if max_rank is None:
        max_rank = min(m, n)
    max_rank = min(max_rank, m, n)

    U = []  # list of (m,) columns
    V = []  # list of (n,) rows
    used_rows = np.zeros(m, dtype=bool)
    used_cols = np.zeros(n, dtype=bool)
    approx_norm2 = 0.0
    i_star = 0
    rank = 0

    for _ in range(max_rank):
        row = np.asarray(get_row(i_star), dtype=np.complex128).copy()
        for k in range(rank):
            row -= U[k][i_star] * V[k]
        used_rows[i_star] = True

        absrow = np.abs(row)
        absrow[used_cols] = -1.0
        j_star = int(np.argmax(absrow))
        delta = row[j_star]
        if np.abs(delta) < 1e-300 or absrow[j_star] <= 0.0:
            # Residual row vanished: hop to an unused row and retry, else done.
            rem = np.flatnonzero(~used_rows)
            if rem.size == 0:
                break
            i_star = int(rem[0])
            continue

        v = row / delta
        col = np.asarray(get_col(j_star), dtype=np.complex128).copy()
        for k in range(rank):
            col -= V[k][j_star] * U[k]
        used_cols[j_star] = True
        u = col

        un = float(np.linalg.norm(u))
        vn = float(np.linalg.norm(v))
        cross = 0.0
        for k in range(rank):
            cross += np.real(np.vdot(U[k], u) * np.vdot(V[k], v))
        approx_norm2 += 2.0 * cross + (un * vn) ** 2

        U.append(u)
        V.append(v)
        rank += 1

        if approx_norm2 <= 0.0 or un * vn <= tol * np.sqrt(approx_norm2):
            break

        abscol = np.abs(col)
        abscol[used_rows] = -1.0
        if not (~used_rows).any():
            break
        i_star = int(np.argmax(abscol))

    if rank == 0:
        Uz = np.zeros((m, 0), dtype=np.complex128)
        Vz = np.zeros((0, n), dtype=np.complex128)
        return (Uz, Vz, used_rows, used_cols) if return_pivots else (Uz, Vz)
    Uo, Vo = np.array(U).T.copy(), np.array(V).copy()
    return (Uo, Vo, used_rows, used_cols) if return_pivots else (Uo, Vo)


_NUMPY_BLAS = []
_NUMPY_CBLAS = {}


def numpy_cblas(names):
    """The addresses of numpy's bundled OpenBLAS's ILP64 ``cblas_<name>``
    for each of `names`, in order, or None when numpy bundles no OpenBLAS
    with all of them. Looked up once per tuple of names."""
    names = tuple(names)
    if names not in _NUMPY_CBLAS:
        _NUMPY_CBLAS[names] = _find_numpy_blas(names)
    return _NUMPY_CBLAS[names]


def numpy_blas():
    """`[cblas_ddot, cblas_zdotc_sub]` of the OpenBLAS numpy's wheel bundles,
    as addresses, or None when there is none beside numpy (a numpy built
    against another BLAS). They are the two calls `aca_partial`'s stopping
    test makes through numpy (`np.linalg.norm` of a complex vector is two
    stride-2 `ddot`s, `np.vdot` one `zdotc`), so the C++ driver makes the
    same ones: a sum's order is the kernel's. Looked up once."""
    if not _NUMPY_BLAS:
        _NUMPY_BLAS.append(_find_numpy_blas())
    return _NUMPY_BLAS[0]


def _find_numpy_blas(names=("ddot", "zdotc_sub")):
    import ctypes
    import glob
    from pathlib import Path

    libs = Path(np.__file__).resolve().parent.parent / "numpy.libs"
    for path in sorted(glob.glob(str(libs / "*openblas64*"))):
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        got = []
        for name in names:
            for sym in (f"scipy_cblas_{name}64_", f"cblas_{name}64_"):
                if hasattr(lib, sym):
                    got.append(ctypes.cast(getattr(lib, sym), ctypes.c_void_p).value)
                    break
        if len(got) == len(names):
            return got
    return None


class HMatrix(_Cancelable):
    """Hierarchical matrix: a set of dense (near) and low-rank (far) blocks
    tiling an n x n matrix, with a fast matvec.

    near : list of (row_idx, col_idx, D)            D: (|row|, |col|)
    far  : list of (row_idx, col_idx, U, V)         U@V approximates the block
    precond_extra : optional list of (row_idx, col_idx, D) dense reconstructions
        of the first-ring far blocks — NOT part of the operator (the far list
        already represents them as low-rank); used only to strengthen the
        GMRES preconditioner's near-field.
    """

    def __init__(self, n, near, far, precond_extra=None, cancel=None):
        self.n = n
        self.near = near
        self.far = far
        self.precond_extra = precond_extra or []
        self._cancel = cancel

    def matvec(self, x):
        # GMRES calls this every iteration; one check per matvec aborts the
        # solve within a single iteration (a matvec is fast; per-block would be
        # overkill). No-op when no token was threaded in.
        self._checkpoint()
        x = np.asarray(x)
        y = np.zeros(self.n, dtype=np.complex128)
        for I, J, D in self.near:
            y[I] += D @ x[J]
        for I, J, U, V in self.far:
            y[I] += U @ (V @ x[J])
        return y

    def matmat(self, X):
        """Apply to all columns of X (n, nrhs) at once via BLAS-3 block
        products — the batched analogue of `matvec` for multi-RHS solves."""
        self._checkpoint()
        X = np.asarray(X)
        Y = np.zeros((self.n, X.shape[1]), dtype=np.complex128)
        for I, J, D in self.near:
            Y[I] += D @ X[J]
        for I, J, U, V in self.far:
            Y[I] += U @ (V @ X[J])
        return Y

    def storage(self):
        """Number of complex scalars stored (vs n^2 for dense)."""
        s = sum(D.size for _, _, D in self.near)
        s += sum(U.size + V.size for _, _, U, V in self.far)
        return s

    def stats(self):
        near_area = sum(D.size for _, _, D in self.near)
        ranks = [U.shape[1] for _, _, U, _ in self.far]
        return {
            "n": self.n,
            "n_near": len(self.near),
            "n_far": len(self.far),
            "storage": self.storage(),
            "dense_storage": self.n * self.n,
            "compression": self.storage() / (self.n * self.n),
            "near_area": near_area,
            "max_rank": max(ranks) if ranks else 0,
            "mean_rank": float(np.mean(ranks)) if ranks else 0.0,
        }

    def to_dense(self):
        """Reconstruct the full dense matrix (validation / small n only)."""
        Z = np.zeros((self.n, self.n), dtype=np.complex128)
        for I, J, D in self.near:
            Z[np.ix_(I, J)] = D
        for I, J, U, V in self.far:
            Z[np.ix_(I, J)] = U @ V
        return Z


def partition_stats(n, far, near):
    """Summary of a block partition: counts and the fraction of the n x n
    matrix area that falls in far (compressible) vs near (dense) blocks.
    """
    far_area = sum(b[0].size * b[1].size for b in far)
    near_area = sum(b[0].size * b[1].size for b in near)
    total = n * n
    return {
        "n": n,
        "n_far": len(far),
        "n_near": len(near),
        "far_area": far_area,
        "near_area": near_area,
        "covered": far_area + near_area,
        "total": total,
        "far_frac": far_area / total if total else 0.0,
        "near_frac": near_area / total if total else 0.0,
    }
