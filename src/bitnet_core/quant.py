"""BitNet b1.58 Quantization Primitives.

Implements mathematical quantization operators for weights (ternary {-1, 0, 1})
and activations (8-bit integer [-127, 127]) with formal scaling factor derivation.

Reference:
    "The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits"
    Shuming Ma, Hongyu Wang, Lingxiao Ma, Lei Wang, Wenhui Wang,
    Saksham Bhatia, Tsun-Hung Tsai, Mohammad Faghihi, Saksham Bhatia,
    Li Dong, Shaohan Huang, Furu Wei (Microsoft Research, 2024).
"""

from __future__ import annotations
import numpy as np
from typing import Tuple, Union


def absmean_quantize_weights(
    weights: np.ndarray,
    per_channel: bool = False,
    eps: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray]:
    r"""Quantize continuous floating-point weights into ternary values {-1, 0, 1}.

    Math:
        gamma = 1 / (M * N) * sum(|W_ij|)   (or per-channel gamma_i = 1 / N * sum(|W_ij|))
        W_tilde = Clip(Round(W / (gamma + eps)), -1, 1)

    Args:
        weights: Input weight tensor of shape (..., d_in) or (d_out, d_in).
        per_channel: If True, computes scaling factor per output channel (along last axis or axis 1).
        eps: Small epsilon to prevent division by zero.

    Returns:
        Tuple of (quantized_weights, gamma_scale):
            quantized_weights: int8 tensor containing strictly {-1, 0, 1}.
            gamma_scale: float or array of scaling factors.
    """
    w = np.asarray(weights, dtype=np.float32)
    if per_channel and w.ndim >= 2:
        # Average absolute magnitude per row/channel (last axis)
        gamma = np.mean(np.abs(w), axis=-1, keepdims=True)
    else:
        gamma = np.mean(np.abs(w))

    # Avoid zero scaling
    scale = np.maximum(gamma, eps)
    scaled = w / scale
    rounded = np.round(scaled)
    w_quant = np.clip(rounded, -1.0, 1.0).astype(np.int8)
    return w_quant, np.asarray(gamma, dtype=np.float32)


def absmax_quantize_activations(
    activations: np.ndarray,
    bits: int = 8,
    per_token: bool = True,
    eps: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray]:
    r"""Quantize activation tensor to signed b-bit integers [-Q_b, Q_b].

    Math:
        Q_b = 2^{b-1} - 1 = 127  (for b = 8)
        beta = max(|X|)  (per token across feature dim d_in)
        X_tilde = Clip(Round(X * (Q_b / (beta + eps))), -Q_b, Q_b)

    Args:
        activations: Float activation tensor of shape (..., d_in).
        bits: Target integer precision (default 8 bit -> [-127, 127]).
        per_token: If True, computes absmax per token vector (last axis).
        eps: Numerical stability constant.

    Returns:
        Tuple of (quantized_activations, beta_scale):
            quantized_activations: int8 tensor in range [-Q_b, Q_b].
            beta_scale: Float or tensor of absmax values.
    """
    x = np.asarray(activations, dtype=np.float32)
    q_b = float((1 << (bits - 1)) - 1)

    if per_token and x.ndim >= 1:
        beta = np.max(np.abs(x), axis=-1, keepdims=True)
    else:
        beta = np.max(np.abs(x), keepdims=True if x.ndim > 0 else False)

    scale = np.maximum(beta, eps)
    scaled = x * (q_b / scale)
    rounded = np.round(scaled)
    x_quant = np.clip(rounded, -q_b, q_b).astype(np.int8)
    return x_quant, beta.astype(np.float32)


def dequantize(
    y_int: np.ndarray,
    gamma: Union[np.ndarray, float],
    beta: Union[np.ndarray, float],
    bits: int = 8,
) -> np.ndarray:
    r"""Dequantize integer accumulator matrix product back to floating point scale.

    Math:
        Y = (beta * gamma / Q_b) * Y_int

    Args:
        y_int: Integer matrix product tensor (int32 or float).
        gamma: Weight scale factor.
        beta: Activation scale factor.
        bits: Integer bitwidth used for activations (default 8).

    Returns:
        Dequantized float32 output tensor.
    """
    q_b = float((1 << (bits - 1)) - 1)
    b = np.asarray(beta, dtype=np.float32)
    g = np.asarray(gamma, dtype=np.float32)

    if g.ndim == 2 and g.shape[-1] == 1:
        g = g.squeeze(-1)
    elif g.ndim > 0 and g.size == y_int.shape[-1]:
        g = g.reshape(-1)

    scale = (b * g) / q_b
    return (y_int.astype(np.float32) * scale).astype(np.float32)
