"""Tests for the GEMM golden model.

The model is the reference the RTL is checked against, so it is itself
checked against plain numpy matrix multiplication.
"""
import numpy as np
import pytest

from golden.mac_model import MODE_W8A8, MODE_W4A8, MODE_W4A4, ACC_MAX, ACC_MIN
from golden.gemm_model import (
    gemm, tile_count, systolic_schedule, make_mask, apply_mask_to_B,
    k_sequencer_ref, MODE_RANGES,
)


def test_tile_count():
    assert tile_count(4, 4) == 1
    assert tile_count(5, 4) == 2
    assert tile_count(47, 4) == 12
    assert tile_count(1, 4) == 1


@pytest.mark.parametrize("M,N,K", [(4, 4, 4), (8, 8, 8), (6, 7, 5), (16, 9, 13), (4, 4, 1)])
def test_gemm_matches_numpy_w8a8(M, N, K):
    rng = np.random.default_rng(1)
    A = rng.integers(-128, 128, (M, K))
    B = rng.integers(-128, 128, (K, N))
    expected = A.astype(np.int64) @ B.astype(np.int64)
    assert np.array_equal(gemm(A, B, MODE_W8A8), expected)


def test_gemm_saturates():
    # 127*127 = 16129 per step; 8388607 / 16129 ~= 520 steps to saturate.
    A = np.full((1, 1000), 127)
    B = np.full((1000, 1), 127)
    assert gemm(A, B, MODE_W8A8)[0][0] == ACC_MAX

    A = np.full((1, 1000), -128)
    B = np.full((1000, 1), 127)
    assert gemm(A, B, MODE_W8A8)[0][0] == ACC_MIN


@pytest.mark.parametrize("P", [2, 4, 8])
@pytest.mark.parametrize("M,N,K", [(4, 4, 4), (6, 7, 5), (8, 8, 8)])
def test_systolic_schedule_reproduces_gemm(P, M, N, K):
    """The skew schedule must produce the same answer as direct multiplication.

    This is the property the RTL implements in hardware; proving it here first
    means an RTL failure is a wiring bug, not a dataflow misunderstanding.
    """
    rng = np.random.default_rng(2)
    A = rng.integers(-128, 128, (M, K))
    B = rng.integers(-128, 128, (K, N))

    # Reconstruct C using only the schedule's (i,j,k) triples. If the schedule
    # is wrong, this disagrees with numpy.
    C = np.zeros((M, N), dtype=np.int64)
    for mt in range(0, M, P):
        for nt in range(0, N, P):
            for (t, i, j, k) in systolic_schedule(P, P, K, P):
                if mt + i < M and nt + j < N:
                    C[mt + i][nt + j] += int(A[mt + i][k]) * int(B[k][nt + j])

    assert np.array_equal(C, A.astype(np.int64) @ B.astype(np.int64))


def test_make_mask_density():
    rng = np.random.default_rng(3)
    mask = make_mask(1000, 0.5, rng)
    assert 0.45 < sum(mask) / 1000 < 0.55


def _transitions(mask):
    """Count 0->1 and 1->0 boundaries: a proxy for how "clustered" a mask is."""
    return sum(1 for a, b in zip(mask, mask[1:]) if a != b)


def test_make_mask_clustered_density_and_run_structure():
    """clustered=True must hit the target density and emit runs, not noise.

    Structured channel pruning removes whole contiguous groups of channels,
    which is what the windowed skip engine is cheap for. A clustered mask
    that were secretly scattered (e.g. if the run-length logic were deleted
    and it fell back to i.i.d. sampling) would still pass a density-only
    check, so we also assert far fewer 0/1 transitions than a scattered mask
    of the same density and K - clustered runs must produce long stretches of
    equal bits, meaning many fewer boundaries.
    """
    K = 2000
    sparsity = 0.5

    rng_clustered = np.random.default_rng(9)
    clustered = make_mask(K, sparsity, rng_clustered, clustered=True)
    density = sum(clustered) / K
    assert 0.45 < density < 0.55

    rng_scattered = np.random.default_rng(10)
    scattered = make_mask(K, sparsity, rng_scattered, clustered=False)

    clustered_transitions = _transitions(clustered)
    scattered_transitions = _transitions(scattered)
    # A scattered i.i.d. 0.5-density mask has ~K/2 transitions; runs of
    # length 2-8 should give materially fewer. Half is a generous margin.
    assert clustered_transitions < scattered_transitions / 2


def test_apply_mask_zeroes_the_right_rows():
    rng = np.random.default_rng(4)
    B = rng.integers(1, 128, (20, 5))       # deliberately no zeros
    mask = make_mask(20, 0.5, rng)
    Bm = apply_mask_to_B(B, mask)
    for k in range(20):
        if mask[k]:
            assert np.all(Bm[k] == 0), f"masked row {k} not zeroed"
        else:
            assert np.array_equal(Bm[k], B[k])


def test_masked_gemm_equals_unmasked_on_masked_B():
    """The mask branch must genuinely skip, not just agree when it's a no-op.

    Comparing gemm(A, Bm, mask=mask) against gemm(A, Bm) on an already-zeroed
    Bm can't distinguish "skip logic works" from "skip logic was deleted":
    multiplying by zero and `continue`-skipping give identical results either
    way. Instead we hand the mask branch the *unmasked* B - which is nonzero
    at masked rows - so the skip has to do real work to match the reference
    that has those rows zeroed out. If `continue` in gemm() were ever
    removed, this would fail because masked rows would then be multiplied in.
    """
    rng = np.random.default_rng(5)
    A = rng.integers(-128, 128, (8, 40))
    B = rng.integers(-128, 128, (40, 8))
    mask = make_mask(40, 0.5, rng)
    Bm = apply_mask_to_B(B, mask)

    masked_via_skip = gemm(A, B, MODE_W8A8, mask=mask)
    masked_via_zeroing = gemm(A, Bm, MODE_W8A8)
    assert np.array_equal(masked_via_skip, masked_via_zeroing)

    # And prove the mask is not vacuous: skipping real nonzero rows must
    # actually change the answer relative to not skipping at all.
    unmasked = gemm(A, B, MODE_W8A8)
    assert not np.array_equal(unmasked, masked_via_skip)


def test_k_sequencer_emits_exactly_the_unmasked_indices():
    rng = np.random.default_rng(6)
    for _ in range(500):
        K = int(rng.integers(1, 200))
        W = int(rng.choice([2, 4, 8, 16]))
        mask = make_mask(K, float(rng.random()), rng)
        emitted, _cycles = k_sequencer_ref(mask, W)
        assert emitted == [k for k in range(K) if mask[k] == 0]


def test_k_sequencer_exhaustive_w8():
    """All 256 window patterns. This is what the RTL unit test mirrors."""
    for pat in range(256):
        mask = [(pat >> i) & 1 for i in range(8)]
        emitted, _ = k_sequencer_ref(mask, 8)
        assert emitted == [k for k in range(8) if mask[k] == 0]


def test_k_sequencer_cycles_bounded_by_window():
    """A run of Z skippable entries costs ceil(Z/W) cycles, never Z."""
    mask = [1] * 64
    _, cycles = k_sequencer_ref(mask, 8)
    assert cycles == 8


@pytest.mark.parametrize("mode", [MODE_W8A8, MODE_W4A8, MODE_W4A4])
def test_gemm_runs_in_all_modes(mode):
    """Every mode must produce the exact plain-integer product-sum.

    Unlike the old version of this test, this asserts values, not just shape
    and dtype - deleting mode handling entirely (or breaking range checking
    so an out-of-range operand silently wraps) would fail this immediately.
    """
    rng = np.random.default_rng(7)
    a_lo, a_hi, w_lo, w_hi = MODE_RANGES[mode]
    A = rng.integers(a_lo, a_hi + 1, (4, 8))
    B = rng.integers(w_lo, w_hi + 1, (8, 4))
    C = gemm(A, B, mode)
    expected = A.astype(np.int64) @ B.astype(np.int64)
    assert C.shape == (4, 4)
    assert C.dtype == np.int64
    assert np.array_equal(C, expected)


@pytest.mark.parametrize("mode", [MODE_W8A8, MODE_W4A8, MODE_W4A4])
def test_gemm_rejects_out_of_range_operands(mode):
    """A mode's legal range must actually be enforced, not merely documented.

    This is what makes the range check in gemm() load-bearing: without it, a
    W4A4 caller could pass 8-bit activations/weights and get a "golden"
    answer the hardware - which only ever sees 4 bits - can never reproduce.
    """
    rng = np.random.default_rng(8)
    a_lo, a_hi, w_lo, w_hi = MODE_RANGES[mode]

    A_bad = rng.integers(a_lo, a_hi + 1, (2, 3))
    A_bad[0][0] = a_hi + 1  # one element just past the legal range
    B_ok = rng.integers(w_lo, w_hi + 1, (3, 2))
    with pytest.raises(ValueError):
        gemm(A_bad, B_ok, mode)

    A_ok = rng.integers(a_lo, a_hi + 1, (2, 3))
    B_bad = rng.integers(w_lo, w_hi + 1, (3, 2))
    B_bad[0][0] = w_lo - 1  # one element just below the legal range
    with pytest.raises(ValueError):
        gemm(A_ok, B_bad, mode)
