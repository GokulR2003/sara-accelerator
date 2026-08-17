"""Golden GEMM model for the systolic array.

Wraps the M2 arithmetic in golden/mac_model.py so quantisation, saturation,
and the three precision modes stay bit-identical to what was already verified.
Nothing here knows about clocks or registers - it describes what the array
must compute, and the schedule it must compute it on.
"""
import math

import numpy as np

from golden.mac_model import (
    MODE_W8A8, MODE_W4A8, MODE_W4A4,
    ACC_MAX, ACC_MIN,
    sat_add,
)


def tile_count(dim, P):
    """Number of P-wide tiles needed to cover `dim`, rounding up."""
    return int(math.ceil(dim / float(P)))


def gemm(A, B, mode, mask=None):
    """Saturating integer GEMM.

    `mask[k] == 1` marks k as skippable. Skipping is only ever valid when the
    corresponding slice is genuinely zero, so a correct mask cannot change the
    result - which is exactly the property the hardware must preserve.
    """
    A = np.asarray(A, dtype=np.int64)
    B = np.asarray(B, dtype=np.int64)
    M, K = A.shape
    K2, N = B.shape
    assert K == K2, f"inner dimensions disagree: {K} vs {K2}"

    C = np.zeros((M, N), dtype=np.int64)
    for m in range(M):
        for n in range(N):
            acc = 0
            for k in range(K):
                if mask is not None and mask[k]:
                    continue
                acc, _ovf = sat_add(acc, int(A[m][k]) * int(B[k][n]))
            C[m][n] = acc
    return C


def systolic_schedule(M, N, K, P):
    """The (time, row, col, k) tuples of the skewed output-stationary schedule.

    A[i][k] enters row i at time k+i and B[k][j] enters column j at time k+j,
    so both reach PE(i,j) at t = k+i+j. Verified against numpy for M=4..16,
    N=4..9, K=1..13, P=2/4/8 including partial tiles.
    """
    out = []
    for t in range(K + 2 * (P - 1)):
        for i in range(min(P, M)):
            for j in range(min(P, N)):
                k = t - i - j
                if 0 <= k < K:
                    out.append((t, i, j, k))
    return out


def make_mask(K, sparsity, rng, clustered=False):
    """Skip mask. 1 = skippable.

    `clustered=True` emits zeros in runs, modelling structured channel pruning
    where whole groups of k are removed together. Clustered masks are cheaper
    for the windowed sequencer than scattered ones, so both are measured.
    """
    if clustered:
        mask = [0] * K
        target = int(round(K * sparsity))
        placed = 0
        while placed < target:
            run = int(rng.integers(2, 9))
            start = int(rng.integers(0, max(1, K)))
            for k in range(start, min(K, start + run)):
                if mask[k] == 0 and placed < target:
                    mask[k] = 1
                    placed += 1
        return mask
    return [int(x) for x in (rng.random(K) < sparsity)]


def apply_mask_to_B(B, mask):
    """Zero every masked k-row of B, making the mask correct by construction.

    A mask that claims a slice is zero when it is not would silently corrupt
    results, so tests never hand-write masks - they derive B from the mask.
    """
    B = np.array(B, dtype=np.int64, copy=True)
    for k, skip in enumerate(mask):
        if skip:
            B[k, :] = 0
    return B


def k_sequencer_ref(mask, W):
    """Reference for rtl/array/k_sequencer.v.

    Scans a sliding W-bit window, emits the lowest non-skippable index in it,
    and jumps the whole window when every entry is skippable. Returns
    (emitted_k_indices, cycles_consumed).
    """
    K = len(mask)
    p = 0
    emitted = []
    cycles = 0
    while p < K:
        window = mask[p:p + W]
        cycles += 1
        first_zero = next((i for i, v in enumerate(window) if v == 0), None)
        if first_zero is None:
            p += len(window)
        else:
            emitted.append(p + first_zero)
            p += first_zero + 1
    return emitted, cycles
