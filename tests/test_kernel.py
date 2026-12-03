"""Unit and Arithmetic Invariance Tests for BitNet GEMM Kernels."""

from __future__ import annotations
import numpy as np
import pytest
from bitnet_core.kernel import (
    bit_gemm_pure_add,
    bit_gemm_fast,
    bit_gemm_packed,
    compute_energy_savings,
)
from bitnet_core.packing import pack_weights_2bit, pack_weights_radix3


@pytest.mark.parametrize(
    "batch_shape, k, n",
    [
        ((1,), 32, 16),
        ((4,), 64, 32),
        ((2, 8), 128, 64),
        ((1, 3, 5), 32, 16),
    ],
)
def test_pure_add_vs_fast_parity(batch_shape, k, n):
    """Verify pure addition/subtraction kernel equals fast accumulator identically."""
    np.random.seed(42 + k + n)
    x_shape = batch_shape + (k,)
    x = np.random.randint(-127, 128, size=x_shape, dtype=np.int8)
    w = np.random.choice([-1, 0, 1], size=(n, k), p=[0.33, 0.34, 0.33]).astype(np.int8)

    y_pure = bit_gemm_pure_add(x, w)
    y_fast = bit_gemm_fast(x, w)

    assert y_pure.shape == batch_shape + (n,)
    assert y_fast.shape == batch_shape + (n,)
    assert y_pure.dtype == np.int32
    assert y_fast.dtype == np.int32
    assert np.array_equal(y_pure, y_fast)


def test_packed_gemm_execution():
    """Verify packed GEMM matches direct unpacked GEMM for 2bit and radix3."""
    np.random.seed(77)
    x = np.random.randint(-127, 128, size=(2, 64), dtype=np.int8)
    w = np.random.choice([-1, 0, 1], size=(32, 64), p=[0.3, 0.4, 0.3]).astype(np.int8)

    y_expected = bit_gemm_fast(x, w)

    # 2-bit
    p2, s2 = pack_weights_2bit(w)
    y_2bit = bit_gemm_packed(x, p2, s2, mode="2bit")
    assert np.array_equal(y_expected, y_2bit)

    # Radix-3
    pr3, sr3 = pack_weights_radix3(w)
    y_r3 = bit_gemm_packed(x, pr3, sr3, mode="radix3")
    assert np.array_equal(y_expected, y_r3)


def test_kernel_dimension_mismatch():
    """Verify error handling on dimension mismatch."""
    x = np.zeros((4, 32), dtype=np.int8)
    w = np.zeros((16, 64), dtype=np.int8)  # 64 != 32
    with pytest.raises(ValueError, match="dimension mismatch"):
        bit_gemm_pure_add(x, w)


def test_energy_savings_accounting():
    """Verify energy factor calculations adhere to CMOS 7nm profiles."""
    report = compute_energy_savings(batch_tokens=1024, d_in=2048, d_out=2048)
    
    assert report["operations"]["bitnet_multiplications"] == 0
    assert report["energy_savings_factor"]["vs_fp16"] > 30.0
    assert report["energy_savings_factor"]["vs_fp32"] > 100.0
    assert report["weight_memory_bytes"]["compression_ratio_vs_fp16"] >= 7.0
    assert report["weight_memory_bytes"]["compression_ratio_vs_fp32"] >= 15.0
