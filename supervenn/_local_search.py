"""Iterated local search for the row-weighted gap-minimizing column ordering.

The objective is the weighted number of gaps in the rows of a binary matrix.
For every row containing at least one 1, its number of gaps is

    (# of ones) - 1 - (# of adjacent pairs of ones),

so, up to a permutation-independent constant, minimizing gaps is the same as
maximizing the total weight of adjacent column pairs that share a 1 in some
row.  Let ``C = A.T @ diag(row_weights) @ A`` be the co-occurrence matrix of
the columns of ``A``; then

    gaps(permutation) = constant - sum_j C[permutation[j], permutation[j + 1]].

All move evaluations below work directly with ``C`` and therefore cost O(n^2)
for a permutation of ``n`` columns.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

Score: TypeAlias = int | float


def _weights_array(row_weights: Any, nrows: int) -> NDArray[Any]:
    if row_weights is None:
        return np.ones(nrows, dtype=np.int64)
    weights = np.asarray(row_weights)
    if weights.shape != (nrows,):
        raise ValueError(
            "row_weights must have shape ({},), got {}".format(nrows, weights.shape)
        )
    if np.issubdtype(weights.dtype, np.integer):
        return weights.astype(np.int64, copy=False)
    return weights.astype(np.float64, copy=False)


def cooccurrence_matrix(arr: NDArray[Any], row_weights: Any = None) -> NDArray[Any]:
    """Return ``A.T @ diag(row_weights) @ A`` for the binary matrix ``A``."""
    binary = (np.asarray(arr) != 0).astype(np.int64)
    weights = _weights_array(row_weights, binary.shape[0])
    return cast(NDArray[Any], (binary.T * weights) @ binary)


def path_score(edge_matrix: NDArray[Any], permutation: NDArray[np.intp]) -> Score:
    """Return the total edge weight of the path given by ``permutation``."""
    p = np.asarray(permutation, dtype=np.intp)
    score = edge_matrix[p[:-1], p[1:]].sum()
    if np.issubdtype(edge_matrix.dtype, np.integer):
        return int(score)
    return float(score)


def _as_score(value: Any) -> Score:
    if isinstance(value, (int, np.integer)):
        return int(value)
    return float(value)


def _negative_infinity(dtype: np.dtype[Any]) -> Any:
    if np.issubdtype(dtype, np.integer):
        return np.iinfo(dtype).min
    return -np.inf


def best_two_opt(
    edge_matrix: NDArray[Any], permutation: NDArray[np.intp]
) -> tuple[Score, int, int]:
    """Return the best segment reversal as ``(delta, i, j)``."""
    n = len(permutation)
    if n < 2:
        return 0, -1, -1
    p = permutation
    m = edge_matrix[np.ix_(p, p)]
    adjacent = np.diag(m, 1)
    left = np.zeros_like(m)
    left[1:, :] = m[:-1, :] - adjacent[:, None]
    right = np.zeros_like(m)
    right[:, :-1] = m[:, 1:] - adjacent[None, :]
    delta = left + right
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    delta = np.where(mask, delta, _negative_infinity(m.dtype))
    flat = int(np.argmax(delta))
    i, j = divmod(flat, n)
    best = _as_score(delta[i, j])
    if best <= 0:
        return 0, -1, -1
    return best, i, j


def best_relocate(
    edge_matrix: NDArray[Any], permutation: NDArray[np.intp]
) -> tuple[Score, int, int]:
    """Return the best move of one element to another position as ``(delta, i, k)``."""
    n = len(permutation)
    if n < 3:
        return 0, -1, -1
    p = permutation
    m = edge_matrix[np.ix_(p, p)]
    adjacent = np.diag(m, 1)
    # A[i]: edge (i-1, i+1) - edge (i-1, i) for 1 <= i <= n-2.  For i == n-1
    # there is no (i-1, i+1) edge, but the removed (i-1, i) edge still counts.
    a = np.zeros(n, dtype=m.dtype)
    a[1 : n - 1] = m[np.arange(0, n - 2), np.arange(2, n)] - m[
        np.arange(0, n - 2), np.arange(1, n - 1)
    ]
    a[n - 1] = -m[n - 2, n - 1]
    # B[i]: -edge (i, i+1), only when i+1 exists.
    b = np.zeros(n, dtype=m.dtype)
    b[: n - 1] = -adjacent
    base = (a + b)[:, None]

    # i < k
    lt_extra = np.zeros((n, n), dtype=m.dtype)
    lt_extra[:, : n - 1] = m[:, 1:] - adjacent[None, :]
    delta_lt = base + m + lt_extra
    # i > k
    gt_extra = np.zeros((n, n), dtype=m.dtype)
    gt_extra[:, 1:] = m[:, :-1] - adjacent[None, :]
    delta_gt = base + m + gt_extra

    neg = _negative_infinity(m.dtype)
    delta = np.full((n, n), neg, dtype=m.dtype)
    rows = np.arange(n)[:, None]
    cols = np.arange(n)[None, :]
    delta = np.where(rows < cols, delta_lt, delta)
    delta = np.where(rows > cols, delta_gt, delta)
    flat = int(np.argmax(delta))
    i, k = divmod(flat, n)
    best = _as_score(delta[i, k])
    if best <= 0:
        return 0, -1, -1
    return best, i, k


def apply_relocate(permutation: NDArray[np.intp], i: int, k: int) -> NDArray[np.intp]:
    q = permutation.copy()
    element = q[i]
    if i < k:
        q[i:k] = q[i + 1 : k + 1]
    else:
        q[k + 1 : i + 1] = q[k:i]
    q[k] = element
    return q


def best_swap(
    edge_matrix: NDArray[Any], permutation: NDArray[np.intp]
) -> tuple[Score, int, int]:
    """Return the best swap of two non-adjacent positions as ``(delta, i, j)``."""
    n = len(permutation)
    if n < 4:
        return 0, -1, -1
    p = permutation
    m = edge_matrix[np.ix_(p, p)]
    best: Score = 0
    bi = bj = -1
    # Adjacent swaps are segment reversals and are covered by best_two_opt.
    for i in range(n - 2):
        js = np.arange(i + 2, n)
        # old: (i-1, i) + (i, i+1) + (j-1, j) + (j, j+1)
        old = m[i, i + 1] + m[js - 1, js]
        new = m[i + 1, js] + m[i, js - 1]
        if i > 0:
            old = old + m[i - 1, i]
            new = new + m[i - 1, js]
        edge_after = js + 1
        has_next = edge_after < n
        # add (i, j+1) and lose (j, j+1)
        new = new + np.where(has_next, m[i, np.minimum(edge_after, n - 1)], 0)
        old = old + np.where(has_next, m[js, np.minimum(edge_after, n - 1)], 0)
        delta = new - old
        k = int(np.argmax(delta))
        candidate = _as_score(delta[k])
        if candidate > best:
            best = candidate
            bi, bj = i, int(js[k])
    if best <= 0:
        return 0, -1, -1
    return best, bi, bj


def apply_swap(permutation: NDArray[np.intp], i: int, j: int) -> NDArray[np.intp]:
    q = permutation.copy()
    q[i], q[j] = q[j], q[i]
    return q


def vnd(
    edge_matrix: NDArray[Any],
    permutation: NDArray[np.intp] | Sequence[int],
    stats: dict[str, int] | None = None,
) -> NDArray[np.intp]:
    """Best-improvement variable-neighbourhood descent.

    Neighbourhoods: segment reversal (2-opt), single-element relocation and
    swap.  There is no time limit: the result is a local optimum for those
    three neighbourhoods.
    """
    p = np.asarray(permutation, dtype=np.intp).copy()
    if stats is None:
        stats = {}
    stats.setdefault("steps", 0)
    stats.setdefault("two_opt", 0)
    stats.setdefault("relocate", 0)
    stats.setdefault("swap", 0)
    while True:
        d2, i2, j2 = best_two_opt(edge_matrix, p)
        dr, ir, kr = best_relocate(edge_matrix, p)
        ds, is_, js_ = best_swap(edge_matrix, p)
        best_delta = max(d2, dr, ds)
        if best_delta <= 0:
            break
        if best_delta == d2:
            p[i2 : j2 + 1] = p[i2 : j2 + 1][::-1]
            stats["two_opt"] += 1
        elif best_delta == dr:
            p = apply_relocate(p, ir, kr)
            stats["relocate"] += 1
        else:
            p = apply_swap(p, is_, js_)
            stats["swap"] += 1
        stats["steps"] += 1
    return p


def _perturb(permutation: NDArray[np.intp], rng: np.random.Generator) -> NDArray[np.intp]:
    """Apply a double-bridge kick (or a couple of swaps on tiny paths)."""
    n = len(permutation)
    q = permutation.copy()
    if n < 8:
        for _ in range(2):
            i, j = (int(x) for x in rng.integers(0, n, 2))
            q[i], q[j] = q[j], q[i]
        return q
    for _ in range(1 + int(rng.integers(0, 3))):
        cuts = np.sort(rng.choice(np.arange(1, n), size=3, replace=False))
        a, b, c = (int(x) for x in cuts)
        q = np.concatenate([q[:a], q[b:c], q[a:b], q[c:]])
    return q


def iterated_local_search(
    edge_matrix: NDArray[Any],
    initial_permutation: NDArray[np.intp] | Sequence[int],
    iterations: int,
    seed: int,
) -> NDArray[np.intp]:
    """Improve ``initial_permutation`` and run ``iterations`` perturbation rounds.

    Starting from the local optimum of the initial permutation, each iteration
    perturbs the current best permutation, descends to a local optimum and
    accepts the result only when it improves the path score.  The generator is
    private and fixed-seed, so the result is deterministic.
    """
    p = vnd(edge_matrix, initial_permutation)
    best_score = path_score(edge_matrix, p)
    rng = np.random.default_rng(seed)
    for _ in range(iterations):
        candidate = vnd(edge_matrix, _perturb(p, rng))
        score = path_score(edge_matrix, candidate)
        if score > best_score:
            p = candidate
            best_score = score
    return p
