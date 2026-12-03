"""Unit and Invariance Tests for BitNet b1.58 Quantization Operators."""

from __future__ import annotations
import numpy as np
import pytest
from bitnet_core.quant import (
    absmean_quantize_weights,
    absmax_quantize_activations,
    dequantize,
)


def test_absmean_quantize_weights_ternary_values():
    """Verify all quantized weights fall strictly within {-1, 0, 1}."""
    np.random.seed(42)
    weights = np.random.randn(64, 128).astype(np.float32)
    w_quant, gamma = absmean_quantize_weights(weights, per_channel=False)

    assert w_quant.shape == weights.shape
    assert w_quant.dtype == np.int8
    unique_vals = set(np.unique(w_quant))
    assert unique_vals.issubset({-1, 0, 1})
    assert gamma.shape == ()
    assert gamma > 0.0


def test_absmean_quantize_per_channel():
    """Verify per-channel scaling calculates scaling factors along last axis."""
    weights = np.array([[0.1, -0.2, 0.3], [10.0, -20.0, 30.0]], dtype=np.float32)
    w_quant, gamma = absmean_quantize_weights(weights, per_channel=True)

    assert w_quant.shape == (2, 3)
    assert gamma.shape == (2, 1)
    assert gamma[1, 0] > gamma[0, 0] * 50
    assert set(np.unique(w_quant)).issubset({-1, 0, 1})


def test_absmean_quantize_zero_and_constants():
    """Verify numerical stability on zero and constant tensors."""
    zeros = np.zeros((10, 10), dtype=np.float32)
    w_quant, gamma = absmean_quantize_weights(zeros, eps=1e-7)
    assert np.all(w_quant == 0)
    assert gamma >= 0.0

    ones = np.ones((5, 5), dtype=np.float32) * 5.0
    w_quant_ones, gamma_ones = absmean_quantize_weights(ones)
    assert np.all(w_quant_ones == 1)
    assert np.isclose(gamma_ones, 5.0)


def test_absmax_quantize_activations_range():
    """Verify activations are quantized into signed [-127, 127] integer range."""
    np.random.seed(1337)
    acts = (np.random.randn(4, 16, 64) * 10.0).astype(np.float32)
    x_quant, beta = absmax_quantize_activations(acts, bits=8, per_token=True)

    assert x_quant.shape == acts.shape
    assert x_quant.dtype == np.int8
    assert np.all(x_quant >= -127)
    assert np.all(x_quant <= 127)
    assert beta.shape == (4, 16, 1)
    assert np.all(beta >= 0.0)


def test_quantize_dequantize_reconstruction():
    """Verify dequantization reconstructs sign and relative scale faithfully."""
    np.random.seed(99)
    x = np.array([-2.5, 0.0, 1.25, 2.5], dtype=np.float32)
    w = np.array([-0.8, 0.0, 0.2, 0.9], dtype=np.float32)

    x_q, beta = absmax_quantize_activations(x, bits=8, per_token=False)
    w_q, gamma = absmean_quantize_weights(w, per_channel=False)

    # Simulate scalar integer product
    y_int = (x_q.astype(np.int32) * w_q.astype(np.int32))
    y_dequant = dequantize(y_int, gamma=gamma, beta=beta, bits=8)

    assert y_dequant.shape == x.shape
    # Positives * Positives must be >= 0
    assert y_dequant[0] >= 0  # (-2.5 * -0.8) > 0
    assert y_dequant[1] == 0.0
    assert y_dequant[3] > 0.0
