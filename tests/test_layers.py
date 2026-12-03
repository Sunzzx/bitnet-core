"""Unit and Invariance Tests for BitNet b1.58 Layers (RMSNorm and BitLinear)."""

from __future__ import annotations
import numpy as np
import pytest
from bitnet_core.layers import RMSNorm, BitLinear


def test_rmsnorm_invariance():
    """Verify RMSNorm scales activations such that RMS is approximately 1.0."""
    np.random.seed(42)
    norm = RMSNorm(dim=64)
    x = np.random.randn(2, 10, 64).astype(np.float32) * 5.0

    out = norm(x)
    assert out.shape == x.shape
    assert out.dtype == np.float32

    # Mean square across feature dimension should be approx 1.0
    rms = np.sqrt(np.mean(out ** 2, axis=-1))
    assert np.allclose(rms, 1.0, atol=1e-2)


def test_bitlinear_forward_shape():
    """Verify BitLinear produces correct output shapes for arbitrary batching."""
    layer = BitLinear(in_features=32, out_features=16, bias=True)
    x_2d = np.random.randn(4, 32).astype(np.float32)
    y_2d = layer(x_2d)
    assert y_2d.shape == (4, 16)

    x_3d = np.random.randn(2, 5, 32).astype(np.float32)
    y_3d = layer(x_3d)
    assert y_3d.shape == (2, 5, 16)


def test_bitlinear_pure_add_matches_fast():
    """Verify BitLinear output with use_pure_add is identical to fast mode."""
    layer = BitLinear(in_features=32, out_features=16, per_channel_weights=True)
    x = np.random.randn(3, 32).astype(np.float32)

    y_fast = layer(x, use_pure_add=False)
    y_pure = layer(x, use_pure_add=True)
    assert np.allclose(y_fast, y_pure, atol=1e-5)


def test_bitlinear_quantize_and_pack():
    """Verify pre-quantization and packing cache on BitLinear."""
    layer = BitLinear(in_features=64, out_features=32)
    assert not layer.is_quantized

    layer.quantize_and_pack(mode="2bit")
    assert layer.is_quantized
    assert layer.w_quant is not None
    assert layer.packed_w is not None
    assert layer.packing_mode == "2bit"

    # Forward after packing works seamlessly
    x = np.random.randn(2, 64).astype(np.float32)
    y = layer(x)
    assert y.shape == (2, 32)

    # Radix-3 packing mode
    layer.quantize_and_pack(mode="radix3")
    assert layer.packing_mode == "radix3"
    y_r3 = layer(x)
    assert y_r3.shape == (2, 32)


def test_bitlinear_memory_footprint():
    """Verify reported memory reduction ratios."""
    layer = BitLinear(in_features=128, out_features=128)
    mem = layer.memory_footprint()

    assert mem["fp32_bytes"] == 128 * 128 * 4
    assert mem["compression_ratio_2bit"] == 16.0  # FP32 (32 bits) / 2 bits = 16x
    assert mem["compression_ratio_radix3"] >= 19.9  # 32 / 1.6 approx 20x
