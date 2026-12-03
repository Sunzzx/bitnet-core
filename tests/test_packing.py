"""Unit and Lossless Compression Invariance Tests for BitNet Packing."""

from __future__ import annotations
import numpy as np
import pytest
from bitnet_core.packing import (
    pack_weights_2bit,
    unpack_weights_2bit,
    pack_weights_radix3,
    unpack_weights_radix3,
)


@pytest.mark.parametrize(
    "shape",
    [
        (4,),
        (7,),       # Odd unaligned
        (16, 16),
        (32, 64),
        (3, 7, 11), # Arbitrary 3D shape
        (128, 256),
    ],
)
def test_2bit_lossless_roundtrip(shape):
    """Verify 2-bit packing recovers exact ternary weights across all shapes."""
    np.random.seed(int(np.prod(shape)) % 10000)
    w = np.random.choice([-1, 0, 1], size=shape, p=[0.3, 0.4, 0.3]).astype(np.int8)

    packed, orig_shape = pack_weights_2bit(w)
    unpacked = unpack_weights_2bit(packed, orig_shape)

    assert orig_shape == shape
    assert unpacked.shape == shape
    assert unpacked.dtype == np.int8
    assert np.array_equal(w, unpacked)

    # Verify memory compression factor (approx 4x over int8)
    expected_packed_bytes = int(np.ceil(w.size / 4))
    assert packed.nbytes == expected_packed_bytes


@pytest.mark.parametrize(
    "shape",
    [
        (5,),
        (13,),      # Odd unaligned
        (20, 25),
        (32, 64),
        (2, 5, 17), # 3D unaligned
        (128, 256),
    ],
)
def test_radix3_lossless_roundtrip(shape):
    """Verify Base-3 Radix packing achieves 1.6 bits/weight lossless reconstruction."""
    np.random.seed(int(np.prod(shape)) % 10000 + 7)
    w = np.random.choice([-1, 0, 1], size=shape, p=[0.33, 0.34, 0.33]).astype(np.int8)

    packed, orig_shape = pack_weights_radix3(w)
    unpacked = unpack_weights_radix3(packed, orig_shape)

    assert orig_shape == shape
    assert unpacked.shape == shape
    assert unpacked.dtype == np.int8
    assert np.array_equal(w, unpacked)

    # Verify all packed byte values are <= 242 (3^5 - 1)
    assert np.all(packed <= 242)
    expected_packed_bytes = int(np.ceil(w.size / 5))
    assert packed.nbytes == expected_packed_bytes


def test_all_zeros_and_all_ones_packing():
    """Edge cases: uniform ternary tensors."""
    zeros = np.zeros((10, 10), dtype=np.int8)
    p2, s2 = pack_weights_2bit(zeros)
    assert np.all(unpack_weights_2bit(p2, s2) == 0)

    pr3, sr3 = pack_weights_radix3(zeros)
    assert np.all(unpack_weights_radix3(pr3, sr3) == 0)

    pos_ones = np.ones((10, 10), dtype=np.int8)
    p2, s2 = pack_weights_2bit(pos_ones)
    assert np.all(unpack_weights_2bit(p2, s2) == 1)

    neg_ones = -np.ones((10, 10), dtype=np.int8)
    pr3, sr3 = pack_weights_radix3(neg_ones)
    assert np.all(unpack_weights_radix3(pr3, sr3) == -1)
